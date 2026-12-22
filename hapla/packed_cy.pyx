# cython: language_level=3
# cython: boundscheck=False, wraparound=False, initializedcheck=False
# cython: cdivision=True
"""Exact weighted binary medians with packed distances and incremental updates."""

__author__ = "Jonas Meisner"

import math
import sys
from hashlib import sha256

import numpy as np

from cpython.buffer cimport PyBUF_READ
from cpython.bytes cimport PyBytes_FromStringAndSize
from cpython.memoryview cimport PyMemoryView_FromMemory
from cpython.unicode cimport PyUnicode_FromStringAndSize
from libc.math cimport ceil, lgamma, log, log2
from libc.stdint cimport int32_t, int64_t, uint8_t, uint16_t, uint32_t, uint64_t
from libc.stdlib cimport free, malloc, realloc
from libc.string cimport memcpy, memmove, memset

from hapla._simd cimport (
    hapla_has_avx2,
    hapla_has_avx512,
    hapla_has_avx512_popcnt,
    hapla_has_popcnt,
    hapla_simd_caps,
)

ctypedef uint8_t u8
ctypedef uint32_t u32
ctypedef uint64_t u64

cdef u32 EMPTY = <u32>0xFFFFFFFF
cdef double LOG_1E5 = log(1e-5)
cdef double LOG_1M1E5 = log(1.0 - 1e-5)
cdef bint _LITTLE = sys.byteorder == "little"


cdef extern from *:
    r"""
    #include <stdint.h>
    #include <stddef.h>
    #include <string.h>

    static inline unsigned hapla_ctz(unsigned long long value) {
        return (unsigned)__builtin_ctzll(value);
    }

    #if (HAPLA_POPCNT && !HAPLA_POPCNT_NATIVE) || (!HAPLA_POPCNT_NATIVE && !HAPLA_NEON)
    static inline unsigned hapla_popcount_sw(unsigned long long v) {
        v = v - ((v >> 1) & 0x5555555555555555ULL);
        v = (v & 0x3333333333333333ULL) + ((v >> 2) & 0x3333333333333333ULL);
        return (unsigned)((((v + (v >> 4)) & 0x0F0F0F0F0F0F0F0FULL)
            * 0x0101010101010101ULL) >> 56);
    }
    #endif

    #if HAPLA_POPCNT && !HAPLA_POPCNT_NATIVE
    #define HAPLA_PKD_RT_POPCNT 1
    HAPLA_TARGET_POPCNT
    static unsigned hapla_popcount_hw(unsigned long long value) {
        return (unsigned)__builtin_popcountll(value);
    }
    static inline unsigned hapla_popcount(unsigned long long value) {
        return hapla_has_popcnt() ? hapla_popcount_hw(value) : hapla_popcount_sw(value);
    }
    #elif HAPLA_POPCNT_NATIVE || HAPLA_NEON
    #define HAPLA_PKD_RT_POPCNT 0
    static inline unsigned hapla_popcount(unsigned long long value) {
        return (unsigned)__builtin_popcountll(value);
    }
    #else
    #define HAPLA_PKD_RT_POPCNT 0
    static inline unsigned hapla_popcount(unsigned long long value) {
        return hapla_popcount_sw(value);
    }
    #endif

    #if HAPLA_NEON
    static inline uint8x16_t hapla_xor_cnt2_neon(const uint64_t *a, const uint64_t *b) {
        return vcntq_u8(
            veorq_u8(vreinterpretq_u8_u64(vld1q_u64(a)), vreinterpretq_u8_u64(vld1q_u64(b)))
        );
    }

    static inline uint32x4_t hapla_pop4_q1_neon(uint64_t a0, const uint64_t *__restrict b) {
        uint8x16_t va = vreinterpretq_u8_u64(vdupq_n_u64(a0));
        uint8x16_t b01 = vreinterpretq_u8_u64(vld1q_u64(b));
        uint8x16_t b23 = vreinterpretq_u8_u64(vld1q_u64(b + 2));
        uint32x4_t t01 = vpaddlq_u16(vpaddlq_u8(vcntq_u8(veorq_u8(va, b01))));
        uint32x4_t t23 = vpaddlq_u16(vpaddlq_u8(vcntq_u8(veorq_u8(va, b23))));
        return vpaddq_u32(t01, t23);
    }

    static inline uint32x4_t hapla_pop4_q2_neon(uint8x16_t vx, const uint64_t *__restrict b) {
        uint8x16_t c0 = vcntq_u8(veorq_u8(vx, vreinterpretq_u8_u64(vld1q_u64(b + 0))));
        uint8x16_t c1 = vcntq_u8(veorq_u8(vx, vreinterpretq_u8_u64(vld1q_u64(b + 2))));
        uint8x16_t c2 = vcntq_u8(veorq_u8(vx, vreinterpretq_u8_u64(vld1q_u64(b + 4))));
        uint8x16_t c3 = vcntq_u8(veorq_u8(vx, vreinterpretq_u8_u64(vld1q_u64(b + 6))));
        return vpaddlq_u16(vpaddlq_u8(vpaddq_u8(vpaddq_u8(c0, c1), vpaddq_u8(c2, c3))));
    }

    static inline uint32_t hapla_dist_words_nat(
        const uint64_t *__restrict a, const uint64_t *__restrict b, Py_ssize_t Q
    ) {
        if (Q == 1) return (unsigned)__builtin_popcountll(a[0] ^ b[0]);
        if (Q == 2) return (uint32_t)vaddlvq_u8(hapla_xor_cnt2_neon(a, b));
        uint32_t total = 0;
        Py_ssize_t q = 0;
        while (q + 2 <= Q) {
            uint8x16_t acc = vdupq_n_u8(0);
            Py_ssize_t end = q + 60 < Q ? q + 60 : Q;
            for (; q + 2 <= end; q += 2) {
                acc = vaddq_u8(acc, hapla_xor_cnt2_neon(a + q, b + q));
            }
            total += (uint32_t)vaddlvq_u8(acc);
        }
        if (q < Q) total += (unsigned)__builtin_popcountll(a[q] ^ b[q]);
        return total;
    }

    static inline uint32_t hapla_dist_lim_nat(
        const uint64_t *__restrict a, const uint64_t *__restrict b, Py_ssize_t Q, uint32_t best
    ) {
        if (Q <= 8) return hapla_dist_words_nat(a, b, Q);
        uint32_t d = 0;
        Py_ssize_t q = 0;
        for (; q + 8 <= Q; q += 8) {
            uint8x16_t acc = hapla_xor_cnt2_neon(a + q + 0, b + q + 0);
            acc = vaddq_u8(acc, hapla_xor_cnt2_neon(a + q + 2, b + q + 2));
            acc = vaddq_u8(acc, hapla_xor_cnt2_neon(a + q + 4, b + q + 4));
            acc = vaddq_u8(acc, hapla_xor_cnt2_neon(a + q + 6, b + q + 6));
            d += (uint32_t)vaddlvq_u8(acc);
            if (d > best) return d;
        }
        if (q < Q) d += hapla_dist_words_nat(a + q, b + q, Q - q);
        return d;
    }

    static void hapla_pop_rows_nat(
        const uint64_t *__restrict X, uint32_t *__restrict pop_X, Py_ssize_t U, Py_ssize_t Q
    ) {
        if (Q == 1) {
            Py_ssize_t i = 0;
            for (; i + 4 <= U; i += 4) vst1q_u32(pop_X + i, hapla_pop4_q1_neon(0, X + i));
            for (; i < U; i++) pop_X[i] = (unsigned)__builtin_popcountll(X[i]);
        } else if (Q == 2) {
            uint8x16_t zero = vdupq_n_u8(0);
            Py_ssize_t i = 0;
            for (; i + 4 <= U; i += 4) vst1q_u32(pop_X + i, hapla_pop4_q2_neon(zero, X + i * 2));
            for (; i < U; i++) {
                pop_X[i] = (uint32_t)vaddlvq_u8(vcntq_u8(vreinterpretq_u8_u64(vld1q_u64(X + i * 2))));
            }
        } else {
            for (Py_ssize_t i = 0; i < U; i++) {
                const uint64_t *xi = X + i * Q;
                uint32_t total = 0;
                Py_ssize_t q = 0;
                while (q + 2 <= Q) {
                    uint8x16_t acc = vdupq_n_u8(0);
                    Py_ssize_t end = q + 60 < Q ? q + 60 : Q;
                    for (; q + 2 <= end; q += 2) {
                        acc = vaddq_u8(acc, vcntq_u8(vreinterpretq_u8_u64(vld1q_u64(xi + q))));
                    }
                    total += (uint32_t)vaddlvq_u8(acc);
                }
                if (q < Q) total += (unsigned)__builtin_popcountll(xi[q]);
                pop_X[i] = total;
            }
        }
    }

    static uint8_t hapla_best_center_nat(
        const uint64_t *__restrict x, uint32_t px, const uint64_t *__restrict R_act,
        const uint32_t *__restrict pop_R_act, const uint8_t *__restrict act_idx,
        int n_act, Py_ssize_t Q, uint32_t B, uint32_t *__restrict best_out
    ) {
        if (Q == 1) {
            uint64_t x0 = x[0];
            uint32_t bval = ((B + 1) << 8) | 255u;
            int m = 0;
            if (n_act >= 4) {
                uint32x4_t vbest = vdupq_n_u32(bval);
                uint32x4_t v255 = vdupq_n_u32(255u);
                for (; m + 4 <= n_act; m += 4) {
                    uint32x4_t d4 = hapla_pop4_q1_neon(x0, R_act + m);
                    uint32_t k0 = act_idx[m + 0], k1 = act_idx[m + 1];
                    uint32_t k2 = act_idx[m + 2], k3 = act_idx[m + 3];
                    uint32_t ks[4] = { k0, k1, k2, k3 };
                    uint32x4_t vc = vorrq_u32(vshlq_n_u32(d4, 8), vsubq_u32(v255, vld1q_u32(ks)));
                    vbest = vminq_u32(vbest, vc);
                }
                bval = vminvq_u32(vbest);
            }
            for (; m < n_act; m++) {
                uint32_t c = ((unsigned)__builtin_popcountll(x0 ^ R_act[m]) << 8)
                           | (255u - (uint32_t)act_idx[m]);
                if (c < bval) bval = c;
            }
            *best_out = bval >> 8;
            return (uint8_t)(255u - (bval & 255u));
        }
        if (Q == 2) {
            uint8x16_t vx = vreinterpretq_u8_u64(vld1q_u64(x));
            uint32_t bval = ((B + 1) << 8) | 255u;
            int m = 0;
            if (n_act >= 4) {
                uint32x4_t vbest = vdupq_n_u32(bval);
                uint32x4_t v255 = vdupq_n_u32(255u);
                for (; m + 4 <= n_act; m += 4) {
                    uint32x4_t d4 = hapla_pop4_q2_neon(vx, R_act + (Py_ssize_t)m * 2);
                    uint32_t k0 = act_idx[m + 0], k1 = act_idx[m + 1];
                    uint32_t k2 = act_idx[m + 2], k3 = act_idx[m + 3];
                    uint32_t ks[4] = { k0, k1, k2, k3 };
                    uint32x4_t vc = vorrq_u32(vshlq_n_u32(d4, 8), vsubq_u32(v255, vld1q_u32(ks)));
                    vbest = vminq_u32(vbest, vc);
                }
                bval = vminvq_u32(vbest);
            }
            for (; m < n_act; m++) {
                uint32_t d = (uint32_t)vaddlvq_u8(hapla_xor_cnt2_neon(x, R_act + (Py_ssize_t)m * 2));
                uint32_t c = (d << 8) | (255u - (uint32_t)act_idx[m]);
                if (c < bval) bval = c;
            }
            *best_out = bval >> 8;
            return (uint8_t)(255u - (bval & 255u));
        }
        uint32_t best = B + 1;
        uint8_t dst = 0;
        for (int m = 0; m < n_act; m++) {
            if (Q > 16) {
                uint32_t pr = pop_R_act[m];
                uint32_t lb = px >= pr ? px - pr : pr - px;
                if (lb > best) continue;
            }
            uint32_t d = hapla_dist_lim_nat(x, R_act + (Py_ssize_t)m * Q, Q, best);
            uint8_t k = act_idx[m];
            if (d < best || (d == best && k > dst)) { best = d; dst = k; }
        }
        *best_out = best;
        return dst;
    }

    static void hapla_best_batch_nat(
        const uint64_t *__restrict X, const uint32_t *__restrict pts, Py_ssize_t n_pts,
        const uint64_t *__restrict R_act, const uint8_t *__restrict act_idx, int n_act,
        uint32_t B, uint32_t *__restrict d_vec, uint8_t *__restrict out_dst
    ) {
        uint32_t inv_k[256];
        for (int m = 0; m < n_act; m++) inv_k[m] = 255u - (uint32_t)act_idx[m];
        uint32_t init = ((B + 1) << 8) | 255u;
        uint32x4_t vinit = vdupq_n_u32(init);
        Py_ssize_t t = 0;
        for (; t + 4 <= n_pts; t += 4) {
            Py_ssize_t i0 = (Py_ssize_t)pts[t + 0], i1 = (Py_ssize_t)pts[t + 1];
            Py_ssize_t i2 = (Py_ssize_t)pts[t + 2], i3 = (Py_ssize_t)pts[t + 3];
            uint8x16_t vx01 = vreinterpretq_u8_u64(vcombine_u64(vld1_u64(X + i0), vld1_u64(X + i1)));
            uint8x16_t vx23 = vreinterpretq_u8_u64(vcombine_u64(vld1_u64(X + i2), vld1_u64(X + i3)));
            uint32x4_t vbest = vinit;
            for (int m = 0; m < n_act; m++) {
                uint8x16_t vr = vreinterpretq_u8_u64(vdupq_n_u64(R_act[m]));
                uint32x4_t t01 = vpaddlq_u16(vpaddlq_u8(vcntq_u8(veorq_u8(vx01, vr))));
                uint32x4_t t23 = vpaddlq_u16(vpaddlq_u8(vcntq_u8(veorq_u8(vx23, vr))));
                uint32x4_t d4 = vpaddq_u32(t01, t23);
                uint32x4_t vc = vorrq_u32(vshlq_n_u32(d4, 8), vdupq_n_u32(inv_k[m]));
                vbest = vminq_u32(vbest, vc);
            }
            uint32_t bs[4];
            vst1q_u32(bs, vbest);
            d_vec[i0] = bs[0] >> 8; out_dst[t + 0] = (uint8_t)(255u - (bs[0] & 255u));
            d_vec[i1] = bs[1] >> 8; out_dst[t + 1] = (uint8_t)(255u - (bs[1] & 255u));
            d_vec[i2] = bs[2] >> 8; out_dst[t + 2] = (uint8_t)(255u - (bs[2] & 255u));
            d_vec[i3] = bs[3] >> 8; out_dst[t + 3] = (uint8_t)(255u - (bs[3] & 255u));
        }
        for (; t < n_pts; t++) {
            Py_ssize_t idx = (Py_ssize_t)pts[t];
            uint32_t best = 0;
            out_dst[t] = hapla_best_center_nat(X + idx, 0, R_act, NULL, act_idx, n_act, 1, B, &best);
            d_vec[idx] = best;
        }
    }

    static Py_ssize_t hapla_scan_chg_nat(
        const uint64_t *__restrict X, const uint32_t *__restrict pop_X,
        uint32_t *__restrict d_vec, const uint8_t *__restrict z,
        const uint64_t *__restrict R_chg, const uint32_t *__restrict pop_R_chg,
        const uint8_t *__restrict c_idx, int changed, int is_max, uint32_t *__restrict hit_idx,
        uint8_t *__restrict hit_dst, Py_ssize_t U, Py_ssize_t Q
    ) {
        Py_ssize_t n_hit = 0;
        if (Q == 1) {
            if (changed == 1) {
                uint64_t r0 = R_chg[0];
                uint8_t k0 = c_idx[0];
                Py_ssize_t i = 0;
                for (; i + 4 <= U; i += 4) {
                    uint32x4_t d4 = hapla_pop4_q1_neon(r0, X + i);
                    uint32x4_t b4 = vld1q_u32(d_vec + i);
                    if (vmaxvq_u32(vcleq_u32(d4, b4))) {
                        uint32_t ds[4];
                        vst1q_u32(ds, d4);
                        for (int t = 0; t < 4; t++) {
                            Py_ssize_t idx = i + t;
                            uint32_t d = ds[t], bi = d_vec[idx];
                            if (is_max ? (d <= bi && z[idx] != k0) : (d < bi || (d == bi && k0 > z[idx]))) {
                                d_vec[idx] = d;
                                hit_idx[n_hit] = (uint32_t)idx;
                                hit_dst[n_hit] = k0;
                                n_hit++;
                            }
                        }
                    }
                }
                for (; i < U; i++) {
                    uint32_t d = (unsigned)__builtin_popcountll(X[i] ^ r0), bi = d_vec[i];
                    if (is_max ? (d <= bi && z[i] != k0) : (d < bi || (d == bi && k0 > z[i]))) {
                        d_vec[i] = d;
                        hit_idx[n_hit] = (uint32_t)i;
                        hit_dst[n_hit] = k0;
                        n_hit++;
                    }
                }
                return n_hit;
            }
            uint32_t inv_k[256];
            for (int m = 0; m < changed; m++) inv_k[m] = 255u - (uint32_t)c_idx[m];
            uint32x4_t v255 = vdupq_n_u32(255u);
            Py_ssize_t i = 0;
            for (; i + 4 <= U; i += 4) {
                uint32x4_t b4 = vld1q_u32(d_vec + i);
                uint32_t ztmp[4] = { z[i], z[i + 1], z[i + 2], z[i + 3] };
                uint32x4_t z4 = vld1q_u32(ztmp);
                uint32x4_t vinit = vorrq_u32(vshlq_n_u32(b4, 8), vsubq_u32(v255, z4));
                uint32x4_t vbest = vinit;
                for (int m = 0; m < changed; m++) {
                    uint32x4_t d4 = hapla_pop4_q1_neon(R_chg[m], X + i);
                    uint32x4_t vc = vorrq_u32(vshlq_n_u32(d4, 8), vdupq_n_u32(inv_k[m]));
                    vbest = vminq_u32(vbest, vc);
                }
                if (vmaxvq_u32(vcgtq_u32(vinit, vbest))) {
                    uint32_t out[4], ini[4];
                    vst1q_u32(out, vbest);
                    vst1q_u32(ini, vinit);
                    for (int t = 0; t < 4; t++) {
                        if (out[t] < ini[t]) {
                            Py_ssize_t idx = i + t;
                            d_vec[idx] = out[t] >> 8;
                            hit_idx[n_hit] = (uint32_t)idx;
                            hit_dst[n_hit++] = (uint8_t)(255u - (out[t] & 255u));
                        }
                    }
                }
            }
            for (; i < U; i++) {
                uint32_t init = (d_vec[i] << 8) | (255u - (uint32_t)z[i]), best = init;
                uint64_t x0 = X[i];
                for (int m = 0; m < changed; m++) {
                    uint32_t c0 = ((unsigned)__builtin_popcountll(x0 ^ R_chg[m]) << 8) | inv_k[m];
                    if (c0 < best) best = c0;
                }
                if (best < init) {
                    d_vec[i] = best >> 8;
                    hit_idx[n_hit] = (uint32_t)i;
                    hit_dst[n_hit++] = (uint8_t)(255u - (best & 255u));
                }
            }
            return n_hit;
        }
        if (Q == 2) {
            if (changed == 1) {
                uint8x16_t vr0 = vreinterpretq_u8_u64(vld1q_u64(R_chg));
                uint8_t k0 = c_idx[0];
                Py_ssize_t i = 0;
                for (; i + 4 <= U; i += 4) {
                    uint32x4_t d4 = hapla_pop4_q2_neon(vr0, X + i * 2);
                    uint32x4_t b4 = vld1q_u32(d_vec + i);
                    if (vmaxvq_u32(vcleq_u32(d4, b4))) {
                        uint32_t ds[4];
                        vst1q_u32(ds, d4);
                        for (int t = 0; t < 4; t++) {
                            Py_ssize_t idx = i + t;
                            uint32_t d = ds[t], bi = d_vec[idx];
                            if (is_max ? (d <= bi && z[idx] != k0) : (d < bi || (d == bi && k0 > z[idx]))) {
                                d_vec[idx] = d;
                                hit_idx[n_hit] = (uint32_t)idx;
                                hit_dst[n_hit++] = k0;
                            }
                        }
                    }
                }
                for (; i < U; i++) {
                    uint32_t d = (uint32_t)vaddlvq_u8(hapla_xor_cnt2_neon(X + i * 2, R_chg));
                    uint32_t bi = d_vec[i];
                    if (is_max ? (d <= bi && z[i] != k0) : (d < bi || (d == bi && k0 > z[i]))) {
                        d_vec[i] = d;
                        hit_idx[n_hit] = (uint32_t)i;
                        hit_dst[n_hit++] = k0;
                    }
                }
                return n_hit;
            }
            uint32_t inv_k[256];
            for (int m = 0; m < changed; m++) inv_k[m] = 255u - (uint32_t)c_idx[m];
            uint32x4_t v255 = vdupq_n_u32(255u);
            Py_ssize_t i = 0;
            for (; i + 4 <= U; i += 4) {
                uint32x4_t b4 = vld1q_u32(d_vec + i);
                uint32_t ztmp[4] = { z[i], z[i + 1], z[i + 2], z[i + 3] };
                uint32x4_t z4 = vld1q_u32(ztmp);
                uint32x4_t vinit = vorrq_u32(vshlq_n_u32(b4, 8), vsubq_u32(v255, z4));
                uint32x4_t vbest = vinit;
                for (int m = 0; m < changed; m++) {
                    uint8x16_t vr = vreinterpretq_u8_u64(vld1q_u64(R_chg + (Py_ssize_t)m * 2));
                    uint32x4_t d4 = hapla_pop4_q2_neon(vr, X + i * 2);
                    uint32x4_t vc = vorrq_u32(vshlq_n_u32(d4, 8), vdupq_n_u32(inv_k[m]));
                    vbest = vminq_u32(vbest, vc);
                }
                if (vmaxvq_u32(vcgtq_u32(vinit, vbest))) {
                    uint32_t out[4], ini[4];
                    vst1q_u32(out, vbest);
                    vst1q_u32(ini, vinit);
                    for (int t = 0; t < 4; t++) {
                        if (out[t] < ini[t]) {
                            Py_ssize_t idx = i + t;
                            d_vec[idx] = out[t] >> 8;
                            hit_idx[n_hit] = (uint32_t)idx;
                            hit_dst[n_hit++] = (uint8_t)(255u - (out[t] & 255u));
                        }
                    }
                }
            }
            for (; i < U; i++) {
                uint32_t init = (d_vec[i] << 8) | (255u - (uint32_t)z[i]), best = init;
                for (int m = 0; m < changed; m++) {
                    uint32_t d = (uint32_t)vaddlvq_u8(
                        hapla_xor_cnt2_neon(X + i * 2, R_chg + (Py_ssize_t)m * 2)
                    );
                    uint32_t c0 = (d << 8) | inv_k[m];
                    if (c0 < best) best = c0;
                }
                if (best < init) {
                    d_vec[i] = best >> 8;
                    hit_idx[n_hit] = (uint32_t)i;
                    hit_dst[n_hit++] = (uint8_t)(255u - (best & 255u));
                }
            }
            return n_hit;
        }
        for (Py_ssize_t i = 0; i < U; i++) {
            uint32_t best = d_vec[i], px = Q > 16 ? pop_X[i] : 0;
            uint8_t old = z[i], dst = old;
            const uint64_t *xi = X + i * Q;
            for (int m = 0; m < changed; m++) {
                uint8_t k = c_idx[m];
                if (Q > 16) {
                    uint32_t pr = pop_R_chg[m];
                    uint32_t lb = px >= pr ? px - pr : pr - px;
                    if (lb > best || (lb == best && k <= dst)) continue;
                }
                uint32_t d = hapla_dist_lim_nat(xi, R_chg + (Py_ssize_t)m * Q, Q, best);
                if (d < best || (d == best && k > dst)) { best = d; dst = k; }
            }
            if (dst != old) {
                d_vec[i] = best;
                hit_idx[n_hit] = (uint32_t)i;
                hit_dst[n_hit] = dst;
                n_hit++;
            }
        }
        return n_hit;
    }

    static void hapla_best4_neon(
        const uint64_t *__restrict X, const uint32_t *__restrict m_idx, Py_ssize_t n_m,
        const uint64_t *__restrict R, int K, Py_ssize_t Q, uint32_t B, uint8_t *__restrict out_dst
    ) {
        uint64_t init = ((uint64_t)(B + 1) << 8) | 255u;
        Py_ssize_t t = 0;
        if (Q == 2) {
            for (; t + 4 <= n_m; t += 4) {
                uint8x16_t x0 = vreinterpretq_u8_u64(vld1q_u64(X + (Py_ssize_t)m_idx[t + 0] * 2));
                uint8x16_t x1 = vreinterpretq_u8_u64(vld1q_u64(X + (Py_ssize_t)m_idx[t + 1] * 2));
                uint8x16_t x2 = vreinterpretq_u8_u64(vld1q_u64(X + (Py_ssize_t)m_idx[t + 2] * 2));
                uint8x16_t x3 = vreinterpretq_u8_u64(vld1q_u64(X + (Py_ssize_t)m_idx[t + 3] * 2));
                uint32x4_t vbest = vdupq_n_u32(((B + 1) << 8) | 255u);
                for (int k = 0; k < K; k++) {
                    uint8x16_t vr = vreinterpretq_u8_u64(vld1q_u64(R + (Py_ssize_t)k * 2));
                    uint8x16_t c0 = vcntq_u8(veorq_u8(x0, vr));
                    uint8x16_t c1 = vcntq_u8(veorq_u8(x1, vr));
                    uint8x16_t c2 = vcntq_u8(veorq_u8(x2, vr));
                    uint8x16_t c3 = vcntq_u8(veorq_u8(x3, vr));
                    uint32x4_t d4 = vpaddlq_u16(vpaddlq_u8(vpaddq_u8(vpaddq_u8(c0, c1), vpaddq_u8(c2, c3))));
                    uint32x4_t vc = vorrq_u32(vshlq_n_u32(d4, 8), vdupq_n_u32(255u - (uint32_t)k));
                    vbest = vminq_u32(vbest, vc);
                }
                uint32_t bs[4];
                vst1q_u32(bs, vbest);
                out_dst[t + 0] = (uint8_t)(255u - (bs[0] & 255u));
                out_dst[t + 1] = (uint8_t)(255u - (bs[1] & 255u));
                out_dst[t + 2] = (uint8_t)(255u - (bs[2] & 255u));
                out_dst[t + 3] = (uint8_t)(255u - (bs[3] & 255u));
            }
        } else if (B < (1u << 23)) {
            uint32x4_t vinit = vdupq_n_u32(((B + 1) << 8) | 255u);
            for (; t + 4 <= n_m; t += 4) {
                const uint64_t *__restrict p0 = X + (Py_ssize_t)m_idx[t + 0] * Q;
                const uint64_t *__restrict p1 = X + (Py_ssize_t)m_idx[t + 1] * Q;
                const uint64_t *__restrict p2 = X + (Py_ssize_t)m_idx[t + 2] * Q;
                const uint64_t *__restrict p3 = X + (Py_ssize_t)m_idx[t + 3] * Q;
                uint32x4_t vbest = vinit;
                for (int k = 0; k < K; k++) {
                    const uint64_t *__restrict rk = R + (Py_ssize_t)k * Q;
                    uint32x4_t vd = vdupq_n_u32(0);
                    Py_ssize_t q = 0;
                    while (q + 2 <= Q) {
                        Py_ssize_t q_end = q + 60 < Q ? q + 60 : Q;
                        uint8x16_t a0 = vdupq_n_u8(0), a1 = vdupq_n_u8(0);
                        uint8x16_t a2 = vdupq_n_u8(0), a3 = vdupq_n_u8(0);
                        for (; q + 2 <= q_end; q += 2) {
                            uint8x16_t vr = vreinterpretq_u8_u64(vld1q_u64(rk + q));
                            a0 = vaddq_u8(a0, vcntq_u8(veorq_u8(vreinterpretq_u8_u64(vld1q_u64(p0 + q)), vr)));
                            a1 = vaddq_u8(a1, vcntq_u8(veorq_u8(vreinterpretq_u8_u64(vld1q_u64(p1 + q)), vr)));
                            a2 = vaddq_u8(a2, vcntq_u8(veorq_u8(vreinterpretq_u8_u64(vld1q_u64(p2 + q)), vr)));
                            a3 = vaddq_u8(a3, vcntq_u8(veorq_u8(vreinterpretq_u8_u64(vld1q_u64(p3 + q)), vr)));
                        }
                        uint32x4_t p01 = vpaddq_u32(
                            vpaddlq_u16(vpaddlq_u8(a0)), vpaddlq_u16(vpaddlq_u8(a1))
                        );
                        uint32x4_t p23 = vpaddq_u32(
                            vpaddlq_u16(vpaddlq_u8(a2)), vpaddlq_u16(vpaddlq_u8(a3))
                        );
                        vd = vaddq_u32(vd, vpaddq_u32(p01, p23));
                    }
                    if (q < Q) {
                        uint8x16_t vr = vreinterpretq_u8_u64(vdupq_n_u64(rk[q]));
                        uint8x16_t x01 = vreinterpretq_u8_u64(
                            vcombine_u64(vld1_u64(p0 + q), vld1_u64(p1 + q))
                        );
                        uint8x16_t x23 = vreinterpretq_u8_u64(
                            vcombine_u64(vld1_u64(p2 + q), vld1_u64(p3 + q))
                        );
                        uint32x4_t t01 = vpaddlq_u16(vpaddlq_u8(vcntq_u8(veorq_u8(x01, vr))));
                        uint32x4_t t23 = vpaddlq_u16(vpaddlq_u8(vcntq_u8(veorq_u8(x23, vr))));
                        vd = vaddq_u32(vd, vpaddq_u32(t01, t23));
                    }
                    uint32x4_t vc = vorrq_u32(vshlq_n_u32(vd, 8), vdupq_n_u32(255u - (uint32_t)k));
                    vbest = vminq_u32(vbest, vc);
                }
                uint32_t bs[4];
                vst1q_u32(bs, vbest);
                out_dst[t + 0] = (uint8_t)(255u - (bs[0] & 255u));
                out_dst[t + 1] = (uint8_t)(255u - (bs[1] & 255u));
                out_dst[t + 2] = (uint8_t)(255u - (bs[2] & 255u));
                out_dst[t + 3] = (uint8_t)(255u - (bs[3] & 255u));
            }
        } else {
            for (; t + 4 <= n_m; t += 4) {
                const uint64_t *__restrict p0 = X + (Py_ssize_t)m_idx[t + 0] * Q;
                const uint64_t *__restrict p1 = X + (Py_ssize_t)m_idx[t + 1] * Q;
                const uint64_t *__restrict p2 = X + (Py_ssize_t)m_idx[t + 2] * Q;
                const uint64_t *__restrict p3 = X + (Py_ssize_t)m_idx[t + 3] * Q;
                uint64_t b0 = init, b1 = init, b2 = init, b3 = init;
                for (int k = 0; k < K; k++) {
                    const uint64_t *__restrict rk = R + (Py_ssize_t)k * Q;
                    uint64_t ik = (uint64_t)(255u - (uint32_t)k);
                    uint32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                    Py_ssize_t q = 0;
                    while (q + 2 <= Q) {
                        Py_ssize_t q_end = q + 60 < Q ? q + 60 : Q;
                        uint8x16_t a0 = vdupq_n_u8(0), a1 = vdupq_n_u8(0);
                        uint8x16_t a2 = vdupq_n_u8(0), a3 = vdupq_n_u8(0);
                        for (; q + 2 <= q_end; q += 2) {
                            uint8x16_t vr = vreinterpretq_u8_u64(vld1q_u64(rk + q));
                            a0 = vaddq_u8(a0, vcntq_u8(veorq_u8(vreinterpretq_u8_u64(vld1q_u64(p0 + q)), vr)));
                            a1 = vaddq_u8(a1, vcntq_u8(veorq_u8(vreinterpretq_u8_u64(vld1q_u64(p1 + q)), vr)));
                            a2 = vaddq_u8(a2, vcntq_u8(veorq_u8(vreinterpretq_u8_u64(vld1q_u64(p2 + q)), vr)));
                            a3 = vaddq_u8(a3, vcntq_u8(veorq_u8(vreinterpretq_u8_u64(vld1q_u64(p3 + q)), vr)));
                        }
                        d0 += (uint32_t)vaddlvq_u8(a0);
                        d1 += (uint32_t)vaddlvq_u8(a1);
                        d2 += (uint32_t)vaddlvq_u8(a2);
                        d3 += (uint32_t)vaddlvq_u8(a3);
                    }
                    if (q < Q) {
                        uint64_t rv = rk[q];
                        d0 += (unsigned)__builtin_popcountll(p0[q] ^ rv);
                        d1 += (unsigned)__builtin_popcountll(p1[q] ^ rv);
                        d2 += (unsigned)__builtin_popcountll(p2[q] ^ rv);
                        d3 += (unsigned)__builtin_popcountll(p3[q] ^ rv);
                    }
                    uint64_t c0 = ((uint64_t)d0 << 8) | ik, c1 = ((uint64_t)d1 << 8) | ik;
                    uint64_t c2 = ((uint64_t)d2 << 8) | ik, c3 = ((uint64_t)d3 << 8) | ik;
                    if (c0 < b0) b0 = c0;
                    if (c1 < b1) b1 = c1;
                    if (c2 < b2) b2 = c2;
                    if (c3 < b3) b3 = c3;
                }
                out_dst[t + 0] = (uint8_t)(255u - (b0 & 255u));
                out_dst[t + 1] = (uint8_t)(255u - (b1 & 255u));
                out_dst[t + 2] = (uint8_t)(255u - (b2 & 255u));
                out_dst[t + 3] = (uint8_t)(255u - (b3 & 255u));
            }
        }
        for (; t < n_m; t++) {
            const uint64_t *__restrict p0 = X + (Py_ssize_t)m_idx[t] * Q;
            uint64_t b0 = init;
            for (int k = 0; k < K; k++) {
                uint32_t d0 = hapla_dist_words_nat(p0, R + (Py_ssize_t)k * Q, Q);
                uint64_t c0 = ((uint64_t)d0 << 8) | (uint64_t)(255u - (uint32_t)k);
                if (c0 < b0) b0 = c0;
            }
            out_dst[t] = (uint8_t)(255u - (b0 & 255u));
        }
    }

    static inline uint64_t hapla_median_word(
        const uint32_t *__restrict crow, Py_ssize_t bits, uint32_t half
    ) {
        uint64_t word = 0;
        Py_ssize_t j = 0;
        if (bits >= 16) {
            uint32x4_t vhalf = vdupq_n_u32(half);
            static const uint8_t bit_arr[16] = {
                1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128
            };
            uint8x16_t vbit = vld1q_u8(bit_arr);
            for (; j + 16 <= bits; j += 16) {
                uint16x8_t m01 = vuzp1q_u16(
                    vreinterpretq_u16_u32(vcgtq_u32(vld1q_u32(crow + j + 0), vhalf)),
                    vreinterpretq_u16_u32(vcgtq_u32(vld1q_u32(crow + j + 4), vhalf))
                );
                uint16x8_t m23 = vuzp1q_u16(
                    vreinterpretq_u16_u32(vcgtq_u32(vld1q_u32(crow + j + 8), vhalf)),
                    vreinterpretq_u16_u32(vcgtq_u32(vld1q_u32(crow + j + 12), vhalf))
                );
                uint8x16_t b = vandq_u8(
                    vuzp1q_u8(vreinterpretq_u8_u16(m01), vreinterpretq_u8_u16(m23)), vbit
                );
                uint64_t lo = (uint64_t)vaddv_u8(vget_low_u8(b));
                uint64_t hi = (uint64_t)vaddv_u8(vget_high_u8(b));
                word |= (lo | (hi << 8)) << j;
            }
        }
        for (; j < bits; j++) word |= ((uint64_t)(crow[j] > half)) << j;
        return word;
    }

    #else

    #define HAPLA_DEF_BASE(SFX, FN_ATTR, INL_ATTR, POP)                                            \
    INL_ATTR static inline uint32_t hapla_dist_words_##SFX(                                        \
        const uint64_t *__restrict a, const uint64_t *__restrict b, Py_ssize_t Q                   \
    ) {                                                                                            \
        switch (Q) {                                                                               \
            case 1: return POP(a[0] ^ b[0]);                                                       \
            case 2: return POP(a[0] ^ b[0]) + POP(a[1] ^ b[1]);                                    \
            case 3: return POP(a[0] ^ b[0]) + POP(a[1] ^ b[1]) + POP(a[2] ^ b[2]);                 \
            case 4:                                                                                \
                return POP(a[0] ^ b[0]) + POP(a[1] ^ b[1]) + POP(a[2] ^ b[2]) + POP(a[3] ^ b[3]);  \
            case 5:                                                                                \
                return POP(a[0] ^ b[0]) + POP(a[1] ^ b[1]) + POP(a[2] ^ b[2]) + POP(a[3] ^ b[3])   \
                     + POP(a[4] ^ b[4]);                                                           \
            case 6:                                                                                \
                return POP(a[0] ^ b[0]) + POP(a[1] ^ b[1]) + POP(a[2] ^ b[2]) + POP(a[3] ^ b[3])   \
                     + POP(a[4] ^ b[4]) + POP(a[5] ^ b[5]);                                        \
            case 7:                                                                                \
                return POP(a[0] ^ b[0]) + POP(a[1] ^ b[1]) + POP(a[2] ^ b[2]) + POP(a[3] ^ b[3])   \
                     + POP(a[4] ^ b[4]) + POP(a[5] ^ b[5]) + POP(a[6] ^ b[6]);                     \
            case 8:                                                                                \
                return POP(a[0] ^ b[0]) + POP(a[1] ^ b[1]) + POP(a[2] ^ b[2]) + POP(a[3] ^ b[3])   \
                     + POP(a[4] ^ b[4]) + POP(a[5] ^ b[5]) + POP(a[6] ^ b[6]) + POP(a[7] ^ b[7]);  \
            default: {                                                                             \
                uint32_t d = 0;                                                                    \
                for (Py_ssize_t q = 0; q < Q; q++) d += POP(a[q] ^ b[q]);                          \
                return d;                                                                          \
            }                                                                                      \
        }                                                                                          \
    }                                                                                              \
                                                                                                   \
    INL_ATTR static inline uint32_t hapla_dist_lim_##SFX(                                          \
        const uint64_t *__restrict a, const uint64_t *__restrict b, Py_ssize_t Q, uint32_t best    \
    ) {                                                                                            \
        if (Q <= 8) return hapla_dist_words_##SFX(a, b, Q);                                        \
        uint32_t d = 0;                                                                            \
        Py_ssize_t q = 0;                                                                          \
        for (; q + 4 <= Q; q += 4) {                                                               \
            d += POP(a[q + 0] ^ b[q + 0]) + POP(a[q + 1] ^ b[q + 1])                               \
               + POP(a[q + 2] ^ b[q + 2]) + POP(a[q + 3] ^ b[q + 3]);                              \
            if (d > best) return d;                                                                \
        }                                                                                          \
        for (; q < Q; q++) d += POP(a[q] ^ b[q]);                                                  \
        return d;                                                                                  \
    }                                                                                              \
                                                                                                   \
    FN_ATTR static void hapla_pop_rows_##SFX(                                                      \
        const uint64_t *__restrict X, uint32_t *__restrict pop_X, Py_ssize_t U, Py_ssize_t Q       \
    ) {                                                                                            \
        if (Q == 1) {                                                                              \
            for (Py_ssize_t i = 0; i < U; i++) pop_X[i] = POP(X[i]);                               \
        } else {                                                                                   \
            for (Py_ssize_t i = 0; i < U; i++) {                                                   \
                const uint64_t *__restrict xi = X + i * Q;                                         \
                uint32_t s = 0;                                                                    \
                for (Py_ssize_t q = 0; q < Q; q++) s += POP(xi[q]);                                \
                pop_X[i] = s;                                                                      \
            }                                                                                      \
        }                                                                                          \
    }                                                                                              \
                                                                                                   \
    FN_ATTR static uint8_t hapla_best_center_##SFX(                                                   \
        const uint64_t *__restrict x, uint32_t px, const uint64_t *__restrict R_act,               \
        const uint32_t *__restrict pop_R_act, const uint8_t *__restrict act_idx,                   \
        int n_act, Py_ssize_t Q, uint32_t B, uint32_t *__restrict best_out                         \
    ) {                                                                                            \
        uint64_t best = ((uint64_t)(B + 1) << 8) | 255u;                                           \
        if (Q == 1) {                                                                              \
            uint64_t x0 = x[0];                                                                    \
            int m = 0;                                                                             \
            for (; m + 4 <= n_act; m += 4) {                                                       \
                uint64_t c0 = ((uint64_t)POP(x0 ^ R_act[m + 0]) << 8) | (uint64_t)(255u - act_idx[m + 0]); \
                uint64_t c1 = ((uint64_t)POP(x0 ^ R_act[m + 1]) << 8) | (uint64_t)(255u - act_idx[m + 1]); \
                uint64_t c2 = ((uint64_t)POP(x0 ^ R_act[m + 2]) << 8) | (uint64_t)(255u - act_idx[m + 2]); \
                uint64_t c3 = ((uint64_t)POP(x0 ^ R_act[m + 3]) << 8) | (uint64_t)(255u - act_idx[m + 3]); \
                if (c0 < best) best = c0;                                                          \
                if (c1 < best) best = c1;                                                          \
                if (c2 < best) best = c2;                                                          \
                if (c3 < best) best = c3;                                                          \
            }                                                                                      \
            for (; m < n_act; m++) {                                                               \
                uint64_t c = ((uint64_t)POP(x0 ^ R_act[m]) << 8) | (uint64_t)(255u - act_idx[m]);  \
                if (c < best) best = c;                                                            \
            }                                                                                      \
        } else if (Q == 2) {                                                                       \
            uint64_t x0 = x[0], x1 = x[1];                                                         \
            for (int m = 0; m < n_act; m++) {                                                      \
                const uint64_t *__restrict r = R_act + (Py_ssize_t)m * 2;                          \
                uint64_t d = (uint64_t)(POP(x0 ^ r[0]) + POP(x1 ^ r[1]));                          \
                uint64_t c = (d << 8) | (uint64_t)(255u - act_idx[m]);                             \
                if (c < best) best = c;                                                            \
            }                                                                                      \
        } else {                                                                                   \
            for (int m = 0; m < n_act; m++) {                                                      \
                uint32_t bd = (uint32_t)(best >> 8);                                               \
                if (Q > 16) {                                                                      \
                    uint32_t pr = pop_R_act[m];                                                    \
                    uint32_t lb = px >= pr ? px - pr : pr - px;                                    \
                    if (lb > bd) continue;                                                         \
                }                                                                                  \
                uint64_t d = (uint64_t)hapla_dist_lim_##SFX(x, R_act + (Py_ssize_t)m * Q, Q, bd);  \
                uint64_t c = (d << 8) | (uint64_t)(255u - act_idx[m]);                             \
                if (c < best) best = c;                                                            \
            }                                                                                      \
        }                                                                                          \
        *best_out = (uint32_t)(best >> 8);                                                         \
        return (uint8_t)(255u - (best & 255u));                                                    \
    }                                                                                              \
                                                                                                   \
    FN_ATTR static void hapla_best_batch_##SFX(                                                       \
        const uint64_t *__restrict X, const uint32_t *__restrict pts, Py_ssize_t n_pts,            \
        const uint64_t *__restrict R_act, const uint8_t *__restrict act_idx, int n_act,            \
        uint32_t B, uint32_t *__restrict d_vec, uint8_t *__restrict out_dst                        \
    ) {                                                                                            \
        uint64_t inv_k[256];                                                                       \
        for (int m = 0; m < n_act; m++) inv_k[m] = (uint64_t)(255u - act_idx[m]);                  \
        uint64_t init = ((uint64_t)(B + 1) << 8) | 255u;                                           \
        for (Py_ssize_t t = 0; t < n_pts; t++) {                                                   \
            Py_ssize_t idx = (Py_ssize_t)pts[t];                                                   \
            uint64_t x0 = X[idx], best = init;                                                     \
            int m = 0;                                                                             \
            for (; m + 4 <= n_act; m += 4) {                                                       \
                uint64_t c0 = ((uint64_t)POP(x0 ^ R_act[m + 0]) << 8) | inv_k[m + 0];              \
                uint64_t c1 = ((uint64_t)POP(x0 ^ R_act[m + 1]) << 8) | inv_k[m + 1];              \
                uint64_t c2 = ((uint64_t)POP(x0 ^ R_act[m + 2]) << 8) | inv_k[m + 2];              \
                uint64_t c3 = ((uint64_t)POP(x0 ^ R_act[m + 3]) << 8) | inv_k[m + 3];              \
                if (c0 < best) best = c0;                                                          \
                if (c1 < best) best = c1;                                                          \
                if (c2 < best) best = c2;                                                          \
                if (c3 < best) best = c3;                                                          \
            }                                                                                      \
            for (; m < n_act; m++) {                                                               \
                uint64_t c = ((uint64_t)POP(x0 ^ R_act[m]) << 8) | inv_k[m];                       \
                if (c < best) best = c;                                                            \
            }                                                                                      \
            d_vec[idx] = (uint32_t)(best >> 8);                                                    \
            out_dst[t] = (uint8_t)(255u - (best & 255u));                                          \
        }                                                                                          \
    }                                                                                              \
                                                                                                   \
    FN_ATTR static Py_ssize_t hapla_scan_chg_##SFX(                                                   \
        const uint64_t *__restrict X, const uint32_t *__restrict pop_X,                            \
        uint32_t *__restrict d_vec, const uint8_t *__restrict z,                                   \
        const uint64_t *__restrict R_chg, const uint32_t *__restrict pop_R_chg,                    \
        const uint8_t *__restrict c_idx, int changed, int is_max,                                  \
        uint32_t *__restrict hit_idx, uint8_t *__restrict hit_dst, Py_ssize_t U, Py_ssize_t Q      \
    ) {                                                                                            \
        Py_ssize_t n_hit = 0;                                                                      \
        if (Q == 1) {                                                                              \
            if (changed == 1) {                                                                    \
                uint64_t r0 = R_chg[0];                                                            \
                uint8_t k0 = c_idx[0];                                                             \
                Py_ssize_t i = 0;                                                                  \
                if (is_max) {                                                                      \
                    for (; i + 4 <= U; i += 4) {                                                   \
                        uint32_t d0 = POP(X[i + 0] ^ r0), d1 = POP(X[i + 1] ^ r0);                 \
                        uint32_t d2 = POP(X[i + 2] ^ r0), d3 = POP(X[i + 3] ^ r0);                 \
                        uint32_t b0 = d_vec[i + 0], b1 = d_vec[i + 1];                             \
                        uint32_t b2 = d_vec[i + 2], b3 = d_vec[i + 3];                             \
                        int mask = (d0 <= b0) | ((d1 <= b1) << 1) | ((d2 <= b2) << 2) | ((d3 <= b3) << 3); \
                        if (__builtin_expect(mask != 0, 0)) {                                      \
                            if ((mask & 1) && z[i + 0] != k0) {                                    \
                                d_vec[i + 0] = d0; hit_idx[n_hit] = (uint32_t)(i + 0); hit_dst[n_hit++] = k0; \
                            }                                                                      \
                            if ((mask & 2) && z[i + 1] != k0) {                                    \
                                d_vec[i + 1] = d1; hit_idx[n_hit] = (uint32_t)(i + 1); hit_dst[n_hit++] = k0; \
                            }                                                                      \
                            if ((mask & 4) && z[i + 2] != k0) {                                    \
                                d_vec[i + 2] = d2; hit_idx[n_hit] = (uint32_t)(i + 2); hit_dst[n_hit++] = k0; \
                            }                                                                      \
                            if ((mask & 8) && z[i + 3] != k0) {                                    \
                                d_vec[i + 3] = d3; hit_idx[n_hit] = (uint32_t)(i + 3); hit_dst[n_hit++] = k0; \
                            }                                                                      \
                        }                                                                          \
                    }                                                                              \
                    for (; i < U; i++) {                                                           \
                        uint32_t d = POP(X[i] ^ r0);                                               \
                        if (__builtin_expect(d <= d_vec[i], 0) && z[i] != k0) {                    \
                            d_vec[i] = d; hit_idx[n_hit] = (uint32_t)i; hit_dst[n_hit++] = k0;     \
                        }                                                                          \
                    }                                                                              \
                } else {                                                                           \
                    for (; i + 4 <= U; i += 4) {                                                   \
                        uint32_t d0 = POP(X[i + 0] ^ r0), d1 = POP(X[i + 1] ^ r0);                 \
                        uint32_t d2 = POP(X[i + 2] ^ r0), d3 = POP(X[i + 3] ^ r0);                 \
                        uint32_t b0 = d_vec[i + 0], b1 = d_vec[i + 1];                             \
                        uint32_t b2 = d_vec[i + 2], b3 = d_vec[i + 3];                             \
                        int mask = (d0 <= b0) | ((d1 <= b1) << 1) | ((d2 <= b2) << 2) | ((d3 <= b3) << 3); \
                        if (__builtin_expect(mask != 0, 0)) {                                      \
                            if ((mask & 1) && (d0 < b0 || k0 > z[i + 0])) {                        \
                                d_vec[i + 0] = d0; hit_idx[n_hit] = (uint32_t)(i + 0); hit_dst[n_hit++] = k0; \
                            }                                                                      \
                            if ((mask & 2) && (d1 < b1 || k0 > z[i + 1])) {                        \
                                d_vec[i + 1] = d1; hit_idx[n_hit] = (uint32_t)(i + 1); hit_dst[n_hit++] = k0; \
                            }                                                                      \
                            if ((mask & 4) && (d2 < b2 || k0 > z[i + 2])) {                        \
                                d_vec[i + 2] = d2; hit_idx[n_hit] = (uint32_t)(i + 2); hit_dst[n_hit++] = k0; \
                            }                                                                      \
                            if ((mask & 8) && (d3 < b3 || k0 > z[i + 3])) {                        \
                                d_vec[i + 3] = d3; hit_idx[n_hit] = (uint32_t)(i + 3); hit_dst[n_hit++] = k0; \
                            }                                                                      \
                        }                                                                          \
                    }                                                                              \
                    for (; i < U; i++) {                                                           \
                        uint32_t d = POP(X[i] ^ r0), bi = d_vec[i];                                \
                        if (__builtin_expect(d <= bi, 0) && (d < bi || k0 > z[i])) {               \
                            d_vec[i] = d; hit_idx[n_hit] = (uint32_t)i; hit_dst[n_hit++] = k0;     \
                        }                                                                          \
                    }                                                                              \
                }                                                                                  \
                return n_hit;                                                                      \
            }                                                                                      \
            if (changed == 2) {                                                                    \
                uint64_t r0 = R_chg[0], r1 = R_chg[1];                                             \
                uint8_t k0 = c_idx[0], k1 = c_idx[1];                                              \
                Py_ssize_t i = 0;                                                                  \
                for (; i + 2 <= U; i += 2) {                                                       \
                    uint64_t x0 = X[i], x1 = X[i + 1];                                             \
                    uint32_t d00 = POP(x0 ^ r0), d01 = POP(x0 ^ r1);                               \
                    uint32_t d10 = POP(x1 ^ r0), d11 = POP(x1 ^ r1);                               \
                    uint32_t b0 = d_vec[i], b1 = d_vec[i + 1];                                     \
                    int m0 = (d00 <= b0) | (d01 <= b0);                                            \
                    int m1 = (d10 <= b1) | (d11 <= b1);                                            \
                    if (__builtin_expect((m0 | m1) != 0, 0)) {                                     \
                        if (m0) {                                                                  \
                            uint32_t best = b0;                                                    \
                            uint8_t old = z[i], dst = old;                                         \
                            if (d00 < best || (d00 == best && k0 > dst)) { best = d00; dst = k0; } \
                            if (d01 < best || (d01 == best && k1 > dst)) { best = d01; dst = k1; } \
                            if (dst != old) {                                                      \
                                d_vec[i] = best; hit_idx[n_hit] = (uint32_t)i; hit_dst[n_hit++] = dst; \
                            }                                                                      \
                        }                                                                          \
                        if (m1) {                                                                  \
                            uint32_t best = b1;                                                    \
                            uint8_t old = z[i + 1], dst = old;                                     \
                            if (d10 < best || (d10 == best && k0 > dst)) { best = d10; dst = k0; } \
                            if (d11 < best || (d11 == best && k1 > dst)) { best = d11; dst = k1; } \
                            if (dst != old) {                                                      \
                                d_vec[i + 1] = best; hit_idx[n_hit] = (uint32_t)(i + 1); hit_dst[n_hit++] = dst; \
                            }                                                                      \
                        }                                                                          \
                    }                                                                              \
                }                                                                                  \
                if (i < U) {                                                                       \
                    uint64_t x0 = X[i];                                                            \
                    uint32_t d00 = POP(x0 ^ r0), d01 = POP(x0 ^ r1), b0 = d_vec[i];                \
                    if (__builtin_expect((d00 <= b0) | (d01 <= b0), 0)) {                          \
                        uint32_t best = b0;                                                        \
                        uint8_t old = z[i], dst = old;                                             \
                        if (d00 < best || (d00 == best && k0 > dst)) { best = d00; dst = k0; }     \
                        if (d01 < best || (d01 == best && k1 > dst)) { best = d01; dst = k1; }     \
                        if (dst != old) {                                                          \
                            d_vec[i] = best; hit_idx[n_hit] = (uint32_t)i; hit_dst[n_hit++] = dst; \
                        }                                                                          \
                    }                                                                              \
                }                                                                                  \
                return n_hit;                                                                      \
            }                                                                                      \
            uint64_t inv_k[256];                                                                   \
            for (int m = 0; m < changed; m++) inv_k[m] = (uint64_t)(255u - c_idx[m]);              \
            for (Py_ssize_t i = 0; i < U; i++) {                                                   \
                uint64_t x = X[i];                                                                 \
                uint32_t bi = d_vec[i];                                                            \
                uint64_t best = ((uint64_t)(bi + 1) << 8);                                         \
                int m = 0;                                                                         \
                for (; m + 4 <= changed; m += 4) {                                                 \
                    uint64_t c0 = ((uint64_t)POP(x ^ R_chg[m + 0]) << 8) | inv_k[m + 0];           \
                    uint64_t c1 = ((uint64_t)POP(x ^ R_chg[m + 1]) << 8) | inv_k[m + 1];           \
                    uint64_t c2 = ((uint64_t)POP(x ^ R_chg[m + 2]) << 8) | inv_k[m + 2];           \
                    uint64_t c3 = ((uint64_t)POP(x ^ R_chg[m + 3]) << 8) | inv_k[m + 3];           \
                    if (c0 < best) best = c0;                                                      \
                    if (c1 < best) best = c1;                                                      \
                    if (c2 < best) best = c2;                                                      \
                    if (c3 < best) best = c3;                                                      \
                }                                                                                  \
                for (; m < changed; m++) {                                                         \
                    uint64_t c0 = ((uint64_t)POP(x ^ R_chg[m]) << 8) | inv_k[m];                   \
                    if (c0 < best) best = c0;                                                      \
                }                                                                                  \
                uint32_t bd = (uint32_t)(best >> 8);                                               \
                if (__builtin_expect(bd <= bi, 0)) {                                               \
                    uint8_t dst = (uint8_t)(255u - (best & 255u));                                 \
                    if (bd < bi || dst > z[i]) {                                                   \
                        d_vec[i] = bd;                                                             \
                        hit_idx[n_hit] = (uint32_t)i;                                              \
                        hit_dst[n_hit++] = dst;                                                    \
                    }                                                                              \
                }                                                                                  \
            }                                                                                      \
            return n_hit;                                                                          \
        }                                                                                          \
        for (Py_ssize_t i = 0; i < U; i++) {                                                       \
            uint32_t best = d_vec[i], px = Q > 16 ? pop_X[i] : 0;                                  \
            uint8_t old = z[i], dst = old;                                                         \
            const uint64_t *__restrict xi = X + i * Q;                                             \
            for (int m = 0; m < changed; m++) {                                                    \
                uint8_t k = c_idx[m];                                                              \
                if (Q > 16) {                                                                      \
                    uint32_t pr = pop_R_chg[m];                                                    \
                    uint32_t lb = px >= pr ? px - pr : pr - px;                                    \
                    if (lb > best || (lb == best && k <= dst)) continue;                           \
                }                                                                                  \
                uint32_t d = hapla_dist_lim_##SFX(xi, R_chg + (Py_ssize_t)m * Q, Q, best);         \
                if (d < best || (d == best && k > dst)) { best = d; dst = k; }                     \
            }                                                                                      \
            if (dst != old) {                                                                      \
                d_vec[i] = best; hit_idx[n_hit] = (uint32_t)i; hit_dst[n_hit] = dst; n_hit++;      \
            }                                                                                      \
        }                                                                                          \
        return n_hit;                                                                              \
    }

    static inline uint64_t hapla_median_word(
        const uint32_t *__restrict crow, Py_ssize_t bits, uint32_t half
    ) {
        uint64_t word = 0;
        Py_ssize_t j = 0;
        #if HAPLA_SSE2
        if (bits >= 16) {
            __m128i bias = _mm_set1_epi32((int)0x80000000u);
            __m128i vhalf = _mm_xor_si128(_mm_set1_epi32((int)half), bias);
            for (; j + 16 <= bits; j += 16) {
                __m128i c0 = _mm_cmpgt_epi32(
                    _mm_xor_si128(_mm_loadu_si128((const __m128i *)(crow + j + 0)), bias), vhalf
                );
                __m128i c1 = _mm_cmpgt_epi32(
                    _mm_xor_si128(_mm_loadu_si128((const __m128i *)(crow + j + 4)), bias), vhalf
                );
                __m128i c2 = _mm_cmpgt_epi32(
                    _mm_xor_si128(_mm_loadu_si128((const __m128i *)(crow + j + 8)), bias), vhalf
                );
                __m128i c3 = _mm_cmpgt_epi32(
                    _mm_xor_si128(_mm_loadu_si128((const __m128i *)(crow + j + 12)), bias), vhalf
                );
                __m128i p01 = _mm_packs_epi32(c0, c1);
                __m128i p23 = _mm_packs_epi32(c2, c3);
                uint64_t mask = (uint64_t)(unsigned)_mm_movemask_epi8(_mm_packs_epi16(p01, p23));
                word |= mask << j;
            }
        }
        #endif
        for (; j < bits; j++) word |= ((uint64_t)(crow[j] > half)) << j;
        return word;
    }

    #endif

    // Shared triangle-inequality and D_cc kernels (instantiated per popcnt target)
    #define HAPLA_DEF_TRI(SFX, ATTR, POP)                                                          \
    ATTR static void hapla_update_dcc_##SFX(                                                       \
        const uint64_t *__restrict R_act, const uint64_t *__restrict R_chg,                        \
        const uint64_t *__restrict R_old, const uint8_t *__restrict act_idx, int n_act,            \
        const uint8_t *__restrict c_idx, int changed,                                              \
        const uint8_t *__restrict deact_k, int n_deact,                                            \
        uint32_t *__restrict D_cc, Py_ssize_t Q                                                    \
    ) {                                                                                            \
        for (int m = 0; m < changed; m++) {                                                        \
            uint8_t k = c_idx[m];                                                                  \
            const uint64_t *__restrict rk = R_chg + (Py_ssize_t)m * Q;                             \
            uint32_t *__restrict row_k = D_cc + (Py_ssize_t)k * 256;                               \
            row_k[k] = 0;                                                                          \
            for (int a = 0; a < n_act; a++) {                                                      \
                uint8_t c = act_idx[a];                                                            \
                if (c == k) continue;                                                              \
                uint32_t d = hapla_dist_words_##SFX(rk, R_act + (Py_ssize_t)a * Q, Q);             \
                row_k[c] = d;                                                                      \
                D_cc[(Py_ssize_t)c * 256 + k] = d;                                                 \
            }                                                                                      \
            for (int a = 0; a < n_deact; a++) {                                                    \
                uint8_t dk = deact_k[a];                                                           \
                D_cc[(Py_ssize_t)dk * 256 + k] =                                                   \
                    hapla_dist_words_##SFX(R_old + (Py_ssize_t)dk * Q, rk, Q);                     \
            }                                                                                      \
        }                                                                                          \
    }                                                                                              \
                                                                                                   \
    ATTR static Py_ssize_t hapla_shifted_pass1_##SFX(                                              \
        const uint64_t *__restrict X, const uint64_t *__restrict rk,                               \
        uint32_t *__restrict d_vec, const uint32_t *__restrict next_u,                             \
        uint32_t cur, int64_t elkan_lim, Py_ssize_t Q,                                             \
        uint32_t *__restrict hit_idx, uint32_t *__restrict tmp_d0, uint32_t *__restrict rmax_out   \
    ) {                                                                                            \
        Py_ssize_t cnt = 0;                                                                        \
        uint32_t rmax = 0;                                                                         \
        if (Q == 1) {                                                                              \
            uint64_t rk0 = rk[0];                                                                  \
            while (cur != 0xFFFFFFFFu) {                                                           \
                uint32_t d_new = POP(X[cur] ^ rk0);                                                \
                if (d_new <= d_vec[cur] || ((int64_t)d_new << 1) <= elkan_lim) {                   \
                    d_vec[cur] = d_new;                                                            \
                    if (d_new > rmax) rmax = d_new;                                                \
                } else {                                                                           \
                    hit_idx[cnt] = cur;                                                            \
                    tmp_d0[cnt] = d_new;                                                           \
                    cnt++;                                                                         \
                }                                                                                  \
                cur = next_u[cur];                                                                 \
            }                                                                                      \
        } else {                                                                                   \
            while (cur != 0xFFFFFFFFu) {                                                           \
                uint32_t d_new = hapla_dist_words_##SFX(X + (Py_ssize_t)cur * Q, rk, Q);           \
                if (d_new <= d_vec[cur] || ((int64_t)d_new << 1) <= elkan_lim) {                   \
                    d_vec[cur] = d_new;                                                            \
                    if (d_new > rmax) rmax = d_new;                                                \
                } else {                                                                           \
                    hit_idx[cnt] = cur;                                                            \
                    tmp_d0[cnt] = d_new;                                                           \
                    cnt++;                                                                         \
                }                                                                                  \
                cur = next_u[cur];                                                                 \
            }                                                                                      \
        }                                                                                          \
        *rmax_out = rmax;                                                                          \
        return cnt;                                                                                \
    }                                                                                              \
                                                                                                   \
    ATTR static void hapla_best_tri_##SFX(                                                         \
        const uint64_t *__restrict X, const uint32_t *__restrict pts,                              \
        const uint32_t *__restrict d0s, Py_ssize_t n_pts,                                          \
        const uint64_t *__restrict r_ref, const uint32_t *__restrict dcc_row,                      \
        const uint64_t *__restrict R_act, const uint8_t *__restrict act_idx, int n_act,            \
        int skip_k, Py_ssize_t Q, uint32_t B, uint32_t *__restrict d_vec,                          \
        uint8_t *__restrict out_dst                                                                \
    ) {                                                                                            \
        uint64_t lim2 = (uint64_t)B * 2u + 2u;                                                     \
        if (skip_k >= 0) {                                                                         \
            uint32_t max_d0 = 0;                                                                   \
            for (Py_ssize_t t = 0; t < n_pts; t++) {                                               \
                if (d0s[t] > max_d0) max_d0 = d0s[t];                                              \
            }                                                                                      \
            lim2 = (uint64_t)max_d0 << 1;                                                          \
        }                                                                                          \
        uint64_t keys[256];                                                                        \
        int n_cand = 0;                                                                            \
        if (dcc_row != NULL) {                                                                     \
            for (int m = 0; m < n_act; m++) {                                                      \
                uint8_t k = act_idx[m];                                                            \
                if ((int)k == skip_k) continue;                                                    \
                uint32_t cc = dcc_row[k];                                                          \
                if (skip_k >= 0 && ((uint64_t)cc > lim2 || ((uint64_t)cc == lim2 && (int)k <= skip_k))) { \
                    continue;                                                                      \
                }                                                                                  \
                keys[n_cand++] = ((uint64_t)cc << 8) | (uint64_t)m;                                \
            }                                                                                      \
        } else if (Q == 1) {                                                                       \
            uint64_t rr = r_ref[0];                                                                \
            for (int m = 0; m < n_act; m++) {                                                      \
                uint8_t k = act_idx[m];                                                            \
                if ((int)k == skip_k) continue;                                                    \
                uint32_t cc = POP(rr ^ R_act[m]);                                                  \
                if (skip_k >= 0 && ((uint64_t)cc > lim2 || ((uint64_t)cc == lim2 && (int)k <= skip_k))) { \
                    continue;                                                                      \
                }                                                                                  \
                keys[n_cand++] = ((uint64_t)cc << 8) | (uint64_t)m;                                \
            }                                                                                      \
        } else {                                                                                   \
            for (int m = 0; m < n_act; m++) {                                                      \
                uint8_t k = act_idx[m];                                                            \
                if ((int)k == skip_k) continue;                                                    \
                uint32_t cc = hapla_dist_words_##SFX(r_ref, R_act + (Py_ssize_t)m * Q, Q);         \
                if (skip_k >= 0 && ((uint64_t)cc > lim2 || ((uint64_t)cc == lim2 && (int)k <= skip_k))) { \
                    continue;                                                                      \
                }                                                                                  \
                keys[n_cand++] = ((uint64_t)cc << 8) | (uint64_t)m;                                \
            }                                                                                      \
        }                                                                                          \
        if (n_cand == 0) {                                                                         \
            for (Py_ssize_t t = 0; t < n_pts; t++) {                                               \
                d_vec[pts[t]] = d0s[t];                                                            \
                out_dst[t] = (uint8_t)skip_k;                                                      \
            }                                                                                      \
            return;                                                                                \
        }                                                                                          \
        int do_sort = (n_pts >= 4 && n_cand >= 8);                                                 \
        if (do_sort) {                                                                             \
            int gap = 1;                                                                           \
            while (gap < n_cand / 3) gap = gap * 3 + 1;                                            \
            while (gap >= 1) {                                                                     \
                for (int i = gap; i < n_cand; i++) {                                               \
                    uint64_t kv = keys[i];                                                         \
                    int j = i;                                                                     \
                    while (j >= gap && keys[j - gap] > kv) { keys[j] = keys[j - gap]; j -= gap; }  \
                    keys[j] = kv;                                                                  \
                }                                                                                  \
                gap /= 3;                                                                          \
            }                                                                                      \
        }                                                                                          \
        uint32_t cc_ord[256];                                                                      \
        uint8_t k_ord[256];                                                                        \
        if (Q == 1) {                                                                              \
            uint64_t R_ord[256];                                                                   \
            for (int m = 0; m < n_cand; m++) {                                                     \
                uint8_t om = (uint8_t)(keys[m] & 255u);                                            \
                cc_ord[m] = (uint32_t)(keys[m] >> 8);                                              \
                k_ord[m] = act_idx[om];                                                            \
                R_ord[m] = R_act[om];                                                              \
            }                                                                                      \
            for (Py_ssize_t t = 0; t < n_pts; t++) {                                               \
                Py_ssize_t idx = (Py_ssize_t)pts[t];                                               \
                uint64_t xi = X[idx];                                                              \
                uint32_t d0 = d0s[t];                                                              \
                uint32_t best = skip_k >= 0 ? d0 : (B + 1);                                        \
                uint8_t dst = skip_k >= 0 ? (uint8_t)skip_k : 0;                                   \
                for (int m = 0; m < n_cand; m++) {                                                 \
                    uint32_t cc_m = cc_ord[m];                                                     \
                    if (do_sort && cc_m > d0 && (cc_m - d0) > best) break;                         \
                    uint8_t k = k_ord[m];                                                          \
                    uint32_t lb = cc_m >= d0 ? cc_m - d0 : d0 - cc_m;                              \
                    if (lb > best || (lb == best && k <= dst)) continue;                           \
                    uint32_t d = POP(xi ^ R_ord[m]);                                               \
                    if (d < best || (d == best && k > dst)) { best = d; dst = k; }                 \
                }                                                                                  \
                d_vec[idx] = best;                                                                 \
                out_dst[t] = dst;                                                                  \
            }                                                                                      \
        } else {                                                                                   \
            const uint64_t *r_ord[256];                                                            \
            for (int m = 0; m < n_cand; m++) {                                                     \
                uint8_t om = (uint8_t)(keys[m] & 255u);                                            \
                cc_ord[m] = (uint32_t)(keys[m] >> 8);                                              \
                k_ord[m] = act_idx[om];                                                            \
                r_ord[m] = R_act + (Py_ssize_t)om * Q;                                             \
            }                                                                                      \
            for (Py_ssize_t t = 0; t < n_pts; t++) {                                               \
                Py_ssize_t idx = (Py_ssize_t)pts[t];                                               \
                const uint64_t *__restrict xi = X + idx * Q;                                       \
                uint32_t d0 = d0s[t];                                                              \
                uint32_t best = skip_k >= 0 ? d0 : (B + 1);                                        \
                uint8_t dst = skip_k >= 0 ? (uint8_t)skip_k : 0;                                   \
                for (int m = 0; m < n_cand; m++) {                                                 \
                    uint32_t cc_m = cc_ord[m];                                                     \
                    if (do_sort && cc_m > d0 && (cc_m - d0) > best) break;                         \
                    uint8_t k = k_ord[m];                                                          \
                    uint32_t lb = cc_m >= d0 ? cc_m - d0 : d0 - cc_m;                              \
                    if (lb > best || (lb == best && k <= dst)) continue;                           \
                    uint32_t d = hapla_dist_lim_##SFX(xi, r_ord[m], Q, best);                      \
                    if (d < best || (d == best && k > dst)) { best = d; dst = k; }                 \
                }                                                                                  \
                d_vec[idx] = best;                                                                 \
                out_dst[t] = dst;                                                                  \
            }                                                                                      \
        }                                                                                          \
    }                                                                                              \
                                                                                                   \
    ATTR static Py_ssize_t hapla_scan_chg_tri_##SFX(                                               \
        const uint64_t *__restrict X, uint32_t *__restrict d_vec,                                  \
        const uint32_t *__restrict head, const uint32_t *__restrict next_u,                        \
        const uint32_t *__restrict D_cc, const uint64_t *__restrict R_chg,                         \
        const uint8_t *__restrict act_idx, int n_act,                                              \
        const uint8_t *__restrict c_idx, int changed, uint32_t *__restrict rad,                    \
        uint32_t *__restrict hit_idx, uint8_t *__restrict hit_dst, Py_ssize_t Q                    \
    ) {                                                                                            \
        Py_ssize_t n_hit = 0;                                                                      \
        uint8_t cand_m[256], cand_k[256];                                                          \
        uint32_t cand_dc[256];                                                                     \
        const uint64_t *cand_ptr[256];                                                             \
        for (int a = 0; a < n_act; a++) {                                                          \
            uint8_t c = act_idx[a];                                                                \
            uint32_t cur = head[c];                                                                \
            if (cur == 0xFFFFFFFFu) continue;                                                      \
            const uint32_t *__restrict dcc_row = D_cc + (Py_ssize_t)c * 256;                       \
            uint64_t rmax2 = (uint64_t)rad[c] << 1;                                                \
            int n_cand = 0;                                                                        \
            for (int m = 0; m < changed; m++) {                                                    \
                uint8_t k = c_idx[m];                                                              \
                if (k == c) continue;                                                              \
                uint32_t dc = dcc_row[k];                                                          \
                if ((uint64_t)dc > rmax2 || ((uint64_t)dc == rmax2 && k < c)) continue;            \
                cand_m[n_cand] = (uint8_t)m;                                                       \
                cand_k[n_cand] = k;                                                                \
                cand_dc[n_cand] = dc;                                                              \
                n_cand++;                                                                          \
            }                                                                                      \
            if (n_cand == 0) continue;                                                             \
            uint32_t new_rad = 0;                                                                  \
            if (n_cand == 1) {                                                                     \
                uint8_t k0 = cand_k[0];                                                            \
                uint32_t dc0 = cand_dc[0];                                                         \
                const uint64_t *__restrict r0 = R_chg + (Py_ssize_t)cand_m[0] * Q;                 \
                while (cur != 0xFFFFFFFFu) {                                                       \
                    uint32_t bi = d_vec[cur];                                                      \
                    uint64_t bi2 = (uint64_t)bi << 1;                                              \
                    if (bi2 > (uint64_t)dc0 || (bi2 == (uint64_t)dc0 && k0 > c)) {                 \
                        uint32_t d = hapla_dist_lim_##SFX(X + (Py_ssize_t)cur * Q, r0, Q, bi);     \
                        if (d < bi || (d == bi && k0 > c)) {                                       \
                            d_vec[cur] = d;                                                        \
                            hit_idx[n_hit] = cur;                                                  \
                            hit_dst[n_hit++] = k0;                                                 \
                            cur = next_u[cur];                                                     \
                            continue;                                                              \
                        }                                                                          \
                    }                                                                              \
                    if (bi > new_rad) new_rad = bi;                                                \
                    cur = next_u[cur];                                                             \
                }                                                                                  \
            } else {                                                                               \
                for (int i = 1; i < n_cand; i++) {                                                 \
                    uint32_t dc = cand_dc[i];                                                      \
                    uint8_t cm = cand_m[i], ck = cand_k[i];                                        \
                    int j = i;                                                                     \
                    while (j > 0 && cand_dc[j - 1] > dc) {                                         \
                        cand_dc[j] = cand_dc[j - 1];                                               \
                        cand_m[j] = cand_m[j - 1];                                                 \
                        cand_k[j] = cand_k[j - 1];                                                 \
                        j--;                                                                       \
                    }                                                                              \
                    cand_dc[j] = dc; cand_m[j] = cm; cand_k[j] = ck;                               \
                }                                                                                  \
                for (int m = 0; m < n_cand; m++) {                                                 \
                    cand_ptr[m] = R_chg + (Py_ssize_t)cand_m[m] * Q;                               \
                }                                                                                  \
                uint32_t min_dc = cand_dc[0];                                                      \
                while (cur != 0xFFFFFFFFu) {                                                       \
                    uint32_t bi = d_vec[cur];                                                      \
                    if (((uint64_t)bi << 1) < (uint64_t)min_dc) {                                  \
                        if (bi > new_rad) new_rad = bi;                                            \
                        cur = next_u[cur];                                                         \
                        continue;                                                                  \
                    }                                                                              \
                    uint32_t best = bi;                                                            \
                    uint8_t dst = c;                                                               \
                    const uint64_t *__restrict xi = X + (Py_ssize_t)cur * Q;                       \
                    for (int m = 0; m < n_cand; m++) {                                             \
                        uint32_t dc = cand_dc[m];                                                  \
                        if (dc > bi && (dc - bi) > best) break;                                    \
                        uint8_t k = cand_k[m];                                                     \
                        uint32_t lb = dc >= bi ? dc - bi : bi - dc;                                \
                        if (lb > best || (lb == best && k <= dst)) continue;                       \
                        uint32_t d = hapla_dist_lim_##SFX(xi, cand_ptr[m], Q, best);               \
                        if (d < best || (d == best && k > dst)) { best = d; dst = k; }             \
                    }                                                                              \
                    if (dst != c) {                                                                \
                        d_vec[cur] = best;                                                         \
                        hit_idx[n_hit] = cur;                                                      \
                        hit_dst[n_hit++] = dst;                                                    \
                    } else if (bi > new_rad) {                                                     \
                        new_rad = bi;                                                              \
                    }                                                                              \
                    cur = next_u[cur];                                                             \
                }                                                                                  \
            }                                                                                      \
            rad[c] = new_rad;                                                                      \
        }                                                                                          \
        return n_hit;                                                                              \
    }

    #if HAPLA_AVX512_POPCNT
    HAPLA_TARGET_AVX512_POPCNT_INL
    static inline uint32_t hapla_hsum_u64_avx512(__m512i v) {
        __m256i s256 = _mm256_add_epi64(
            _mm512_castsi512_si256(v), _mm512_extracti64x4_epi64(v, 1));
        __m128i s128 = _mm_add_epi64(
            _mm256_castsi256_si128(s256), _mm256_extracti128_si256(s256, 1));
        return (uint32_t)_mm_cvtsi128_si32(_mm_add_epi64(s128, _mm_unpackhi_epi64(s128, s128)));
    }

    HAPLA_TARGET_AVX512_POPCNT_INL
    static inline uint32_t hapla_dist_words_avx512(
        const uint64_t *__restrict a, const uint64_t *__restrict b, Py_ssize_t Q
    ) {
        if (Q == 1) return (unsigned)__builtin_popcountll(a[0] ^ b[0]);
        if (Q == 2) return (unsigned)__builtin_popcountll(a[0] ^ b[0])
                         + (unsigned)__builtin_popcountll(a[1] ^ b[1]);
        if (Q == 3) return (unsigned)__builtin_popcountll(a[0] ^ b[0])
                         + (unsigned)__builtin_popcountll(a[1] ^ b[1])
                         + (unsigned)__builtin_popcountll(a[2] ^ b[2]);
        __m512i acc = _mm512_setzero_si512();
        Py_ssize_t q = 0;
        for (; q + 8 <= Q; q += 8) {
            __m512i va = _mm512_loadu_si512((const void *)(a + q));
            __m512i vb = _mm512_loadu_si512((const void *)(b + q));
            acc = _mm512_add_epi64(acc, _mm512_popcnt_epi64(_mm512_xor_si512(va, vb)));
        }
        if (q < Q) {
            __mmask8 m = (__mmask8)((1u << (unsigned)(Q - q)) - 1u);
            __m512i va = _mm512_maskz_loadu_epi64(m, a + q);
            __m512i vb = _mm512_maskz_loadu_epi64(m, b + q);
            acc = _mm512_add_epi64(acc, _mm512_popcnt_epi64(_mm512_xor_si512(va, vb)));
        }
        return hapla_hsum_u64_avx512(acc);
    }

    HAPLA_TARGET_AVX512_POPCNT_INL
    static inline uint32_t hapla_dist_lim_avx512(
        const uint64_t *__restrict a, const uint64_t *__restrict b, Py_ssize_t Q, uint32_t best
    ) {
        if (Q <= 8) return hapla_dist_words_avx512(a, b, Q);
        uint32_t d = 0;
        Py_ssize_t q = 0;
        for (; q + 8 <= Q; q += 8) {
            __m512i va = _mm512_loadu_si512((const void *)(a + q));
            __m512i vb = _mm512_loadu_si512((const void *)(b + q));
            d += hapla_hsum_u64_avx512(_mm512_popcnt_epi64(_mm512_xor_si512(va, vb)));
            if (d > best) return d;
        }
        if (q < Q) d += hapla_dist_words_avx512(a + q, b + q, Q - q);
        return d;
    }

    HAPLA_TARGET_AVX512_POPCNT
    static void hapla_pop_rows_avx512(
        const uint64_t *__restrict X, uint32_t *__restrict pop_X, Py_ssize_t U, Py_ssize_t Q
    ) {
        if (Q == 1) {
            Py_ssize_t i = 0;
            for (; i + 8 <= U; i += 8) {
                __m512i p = _mm512_popcnt_epi64(_mm512_loadu_si512((const void *)(X + i)));
                _mm256_storeu_si256((__m256i *)(pop_X + i), _mm512_cvtepi64_epi32(p));
            }
            for (; i < U; i++) pop_X[i] = (unsigned)__builtin_popcountll(X[i]);
        } else {
            for (Py_ssize_t i = 0; i < U; i++) {
                const uint64_t *__restrict xi = X + i * Q;
                __m512i acc = _mm512_setzero_si512();
                Py_ssize_t q = 0;
                for (; q + 8 <= Q; q += 8) {
                    acc = _mm512_add_epi64(acc, _mm512_popcnt_epi64(_mm512_loadu_si512((const void *)(xi + q))));
                }
                if (q < Q) {
                    __mmask8 m = (__mmask8)((1u << (unsigned)(Q - q)) - 1u);
                    acc = _mm512_add_epi64(acc, _mm512_popcnt_epi64(_mm512_maskz_loadu_epi64(m, xi + q)));
                }
                pop_X[i] = hapla_hsum_u64_avx512(acc);
            }
        }
    }

    HAPLA_TARGET_AVX512_POPCNT
    static uint8_t hapla_best_center_avx512(
        const uint64_t *__restrict x, uint32_t px, const uint64_t *__restrict R_act,
        const uint32_t *__restrict pop_R_act, const uint8_t *__restrict act_idx,
        int n_act, Py_ssize_t Q, uint32_t B, uint32_t *__restrict best_out
    ) {
        uint64_t best = ((uint64_t)(B + 1) << 8) | 255u;
        if (Q == 1) {
            uint64_t x0 = x[0];
            __m512i vx = _mm512_set1_epi64((long long)x0);
            __m512i v255 = _mm512_set1_epi64(255);
            __m512i vbest = _mm512_set1_epi64((long long)best);
            int m = 0;
            for (; m + 8 <= n_act; m += 8) {
                __m512i vr = _mm512_loadu_si512((const void *)(R_act + m));
                __m512i vd = _mm512_popcnt_epi64(_mm512_xor_si512(vx, vr));
                __m512i vk = _mm512_cvtepu8_epi64(_mm_loadl_epi64((const __m128i *)(act_idx + m)));
                __m512i vc = _mm512_or_si512(_mm512_slli_epi64(vd, 8), _mm512_sub_epi64(v255, vk));
                vbest = _mm512_min_epu64(vbest, vc);
            }
            if (m < n_act) {
                __mmask8 tm = (__mmask8)((1u << (unsigned)(n_act - m)) - 1u);
                __m512i vr = _mm512_maskz_loadu_epi64(tm, R_act + m);
                __m512i vd = _mm512_popcnt_epi64(_mm512_xor_si512(vx, vr));
                __m128i kb = _mm_maskz_loadu_epi8((__mmask16)tm, act_idx + m);
                __m512i vk = _mm512_cvtepu8_epi64(kb);
                __m512i vc = _mm512_or_si512(_mm512_slli_epi64(vd, 8), _mm512_sub_epi64(v255, vk));
                vbest = _mm512_mask_min_epu64(vbest, tm, vbest, vc);
            }
            best = (uint64_t)_mm512_reduce_min_epu64(vbest);
        } else if (Q == 2) {
            int m = 0;
            if (n_act >= 4) {
                __m512i vx = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)x));
                const __m512i perm_ev = _mm512_setr_epi64(0, 2, 4, 6, 0, 2, 4, 6);
                const __m512i perm_od = _mm512_setr_epi64(1, 3, 5, 7, 1, 3, 5, 7);
                const __m256i v255 = _mm256_set1_epi64x(255);
                __m256i vbest = _mm256_set1_epi64x((long long)best);
                for (; m + 4 <= n_act; m += 4) {
                    __m512i vp = _mm512_popcnt_epi64(
                        _mm512_xor_si512(vx, _mm512_loadu_si512((const void *)(R_act + (Py_ssize_t)m * 2)))
                    );
                    __m256i vd = _mm256_add_epi64(
                        _mm512_castsi512_si256(_mm512_permutexvar_epi64(perm_ev, vp)),
                        _mm512_castsi512_si256(_mm512_permutexvar_epi64(perm_od, vp))
                    );
                    int k4i;
                    memcpy(&k4i, act_idx + m, 4);
                    __m256i vk = _mm256_cvtepu8_epi64(_mm_cvtsi32_si128(k4i));
                    __m256i vc = _mm256_or_si256(_mm256_slli_epi64(vd, 8), _mm256_sub_epi64(v255, vk));
                    vbest = _mm256_min_epu64(vbest, vc);
                }
                __m128i b128 = _mm_min_epu64(_mm256_castsi256_si128(vbest), _mm256_extracti128_si256(vbest, 1));
                b128 = _mm_min_epu64(b128, _mm_unpackhi_epi64(b128, b128));
                _mm_storel_epi64((__m128i *)&best, b128);
            }
            uint64_t x0 = x[0], x1 = x[1];
            for (; m < n_act; m++) {
                const uint64_t *__restrict r = R_act + (Py_ssize_t)m * 2;
                uint64_t d = (uint64_t)(__builtin_popcountll(x0 ^ r[0]) + __builtin_popcountll(x1 ^ r[1]));
                uint64_t c = (d << 8) | (uint64_t)(255u - act_idx[m]);
                if (c < best) best = c;
            }
        } else {
            for (int m = 0; m < n_act; m++) {
                uint32_t bd = (uint32_t)(best >> 8);
                if (Q > 16) {
                    uint32_t pr = pop_R_act[m];
                    uint32_t lb = px >= pr ? px - pr : pr - px;
                    if (lb > bd) continue;
                }
                uint64_t d = (uint64_t)hapla_dist_lim_avx512(x, R_act + (Py_ssize_t)m * Q, Q, bd);
                uint64_t c = (d << 8) | (uint64_t)(255u - act_idx[m]);
                if (c < best) best = c;
            }
        }
        *best_out = (uint32_t)(best >> 8);
        return (uint8_t)(255u - (best & 255u));
    }

    HAPLA_TARGET_AVX512_POPCNT
    static void hapla_best_batch_avx512(
        const uint64_t *__restrict X, const uint32_t *__restrict pts, Py_ssize_t n_pts,
        const uint64_t *__restrict R_act, const uint8_t *__restrict act_idx, int n_act,
        uint32_t B, uint32_t *__restrict d_vec, uint8_t *__restrict out_dst
    ) {
        uint64_t inv_k[256];
        for (int m = 0; m < n_act; m++) inv_k[m] = (uint64_t)(255u - act_idx[m]);
        uint64_t init = ((uint64_t)(B + 1) << 8) | 255u;
        __m512i vinit = _mm512_set1_epi64((long long)init);
        const int n8 = n_act & ~7;
        const __mmask8 tm = (n_act > n8) ? (__mmask8)((1u << (unsigned)(n_act - n8)) - 1u) : 0;
        for (Py_ssize_t t = 0; t < n_pts; t++) {
            Py_ssize_t idx = (Py_ssize_t)pts[t];
            __m512i vx = _mm512_set1_epi64((long long)X[idx]);
            __m512i vbest = vinit;
            for (int m = 0; m < n8; m += 8) {
                __m512i vd = _mm512_popcnt_epi64(
                    _mm512_xor_si512(vx, _mm512_loadu_si512((const void *)(R_act + m)))
                );
                __m512i vc = _mm512_or_si512(
                    _mm512_slli_epi64(vd, 8), _mm512_loadu_si512((const void *)(inv_k + m))
                );
                vbest = _mm512_min_epu64(vbest, vc);
            }
            if (tm) {
                __m512i vd = _mm512_popcnt_epi64(
                    _mm512_xor_si512(vx, _mm512_maskz_loadu_epi64(tm, R_act + n8))
                );
                __m512i vc = _mm512_or_si512(
                    _mm512_slli_epi64(vd, 8), _mm512_maskz_loadu_epi64(tm, inv_k + n8)
                );
                vbest = _mm512_mask_min_epu64(vbest, tm, vbest, vc);
            }
            uint64_t best = (uint64_t)_mm512_reduce_min_epu64(vbest);
            d_vec[idx] = (uint32_t)(best >> 8);
            out_dst[t] = (uint8_t)(255u - (best & 255u));
        }
    }

    HAPLA_TARGET_AVX512_POPCNT
    static Py_ssize_t hapla_scan_chg_avx512(
        const uint64_t *__restrict X, const uint32_t *__restrict pop_X,
        uint32_t *__restrict d_vec, const uint8_t *__restrict z,
        const uint64_t *__restrict R_chg, const uint32_t *__restrict pop_R_chg,
        const uint8_t *__restrict c_idx, int changed, int is_max,
        uint32_t *__restrict hit_idx, uint8_t *__restrict hit_dst, Py_ssize_t U, Py_ssize_t Q
    ) {
        Py_ssize_t n_hit = 0;
        if (Q == 1) {
            if (changed == 1) {
                uint64_t r0 = R_chg[0];
                uint8_t k0 = c_idx[0];
                __m512i vr0 = _mm512_set1_epi64((long long)r0);
                Py_ssize_t i = 0;
                for (; i + 8 <= U; i += 8) {
                    __m256i vd = _mm512_cvtepi64_epi32(
                        _mm512_popcnt_epi64(_mm512_xor_si512(_mm512_loadu_si512((const void *)(X + i)), vr0))
                    );
                    __m256i vb = _mm256_loadu_si256((const __m256i *)(d_vec + i));
                    __mmask8 hm = _mm256_cmple_epu32_mask(vd, vb);
                    if (__builtin_expect(hm != 0, 0)) {
                        uint32_t ds[8];
                        _mm256_storeu_si256((__m256i *)ds, vd);
                        unsigned mask = (unsigned)hm;
                        while (mask) {
                            unsigned t = (unsigned)__builtin_ctz(mask);
                            mask &= mask - 1u;
                            Py_ssize_t idx = i + (Py_ssize_t)t;
                            uint32_t d = ds[t], bi = d_vec[idx];
                            if (is_max ? (z[idx] != k0) : (d < bi || k0 > z[idx])) {
                                d_vec[idx] = d;
                                hit_idx[n_hit] = (uint32_t)idx;
                                hit_dst[n_hit++] = k0;
                            }
                        }
                    }
                }
                for (; i < U; i++) {
                    uint32_t d = (unsigned)__builtin_popcountll(X[i] ^ r0), bi = d_vec[i];
                    if (__builtin_expect(d <= bi, 0) && (is_max ? (z[i] != k0) : (d < bi || k0 > z[i]))) {
                        d_vec[i] = d; hit_idx[n_hit] = (uint32_t)i; hit_dst[n_hit++] = k0;
                    }
                }
                return n_hit;
            }
            uint64_t inv_k[256];
            for (int m = 0; m < changed; m++) inv_k[m] = (uint64_t)(255u - c_idx[m]);
            __m512i v255 = _mm512_set1_epi64(255);
            Py_ssize_t i = 0;
            for (; i + 8 <= U; i += 8) {
                __m512i vx = _mm512_loadu_si512((const void *)(X + i));
                __m512i vb = _mm512_cvtepu32_epi64(_mm256_loadu_si256((const __m256i *)(d_vec + i)));
                __m512i vz = _mm512_cvtepu8_epi64(_mm_loadl_epi64((const __m128i *)(z + i)));
                __m512i vinit = _mm512_or_si512(_mm512_slli_epi64(vb, 8), _mm512_sub_epi64(v255, vz));
                __m512i vbest = vinit;
                for (int m = 0; m < changed; m++) {
                    __m512i vr = _mm512_set1_epi64((long long)R_chg[m]);
                    __m512i vik = _mm512_set1_epi64((long long)inv_k[m]);
                    __m512i vd = _mm512_popcnt_epi64(_mm512_xor_si512(vx, vr));
                    __m512i vc = _mm512_or_si512(_mm512_slli_epi64(vd, 8), vik);
                    vbest = _mm512_min_epu64(vbest, vc);
                }
                __mmask8 hm = _mm512_cmpneq_epu64_mask(vbest, vinit);
                if (__builtin_expect(hm != 0, 0)) {
                    uint64_t out[8];
                    _mm512_storeu_si512((void *)out, vbest);
                    unsigned mask = (unsigned)hm;
                    while (mask) {
                        unsigned t = (unsigned)__builtin_ctz(mask);
                        mask &= mask - 1u;
                        Py_ssize_t idx = i + (Py_ssize_t)t;
                        d_vec[idx] = (uint32_t)(out[t] >> 8);
                        hit_idx[n_hit] = (uint32_t)idx;
                        hit_dst[n_hit++] = (uint8_t)(255u - (out[t] & 255u));
                    }
                }
            }
            for (; i < U; i++) {
                uint64_t x = X[i];
                uint32_t bi = d_vec[i];
                uint64_t init = ((uint64_t)bi << 8) | (uint64_t)(255u - z[i]);
                uint64_t best = init;
                for (int m = 0; m < changed; m++) {
                    uint64_t c0 = ((uint64_t)__builtin_popcountll(x ^ R_chg[m]) << 8) | inv_k[m];
                    if (c0 < best) best = c0;
                }
                if (__builtin_expect(best < init, 0)) {
                    d_vec[i] = (uint32_t)(best >> 8);
                    hit_idx[n_hit] = (uint32_t)i;
                    hit_dst[n_hit++] = (uint8_t)(255u - (best & 255u));
                }
            }
            return n_hit;
        }
        if (Q == 2) {
            if (changed == 1) {
                __m512i vr0 = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)R_chg));
                uint8_t k0 = c_idx[0];
                const __m512i perm_ev = _mm512_setr_epi64(0, 2, 4, 6, 0, 2, 4, 6);
                const __m512i perm_od = _mm512_setr_epi64(1, 3, 5, 7, 1, 3, 5, 7);
                Py_ssize_t i = 0;
                for (; i + 4 <= U; i += 4) {
                    __m512i vp = _mm512_popcnt_epi64(
                        _mm512_xor_si512(_mm512_loadu_si512((const void *)(X + i * 2)), vr0)
                    );
                    __m256i sum64 = _mm256_add_epi64(
                        _mm512_castsi512_si256(_mm512_permutexvar_epi64(perm_ev, vp)),
                        _mm512_castsi512_si256(_mm512_permutexvar_epi64(perm_od, vp))
                    );
                    __m128i vd = _mm256_cvtepi64_epi32(sum64);
                    __m128i vb = _mm_loadu_si128((const __m128i *)(d_vec + i));
                    __mmask8 hm = _mm_cmple_epu32_mask(vd, vb);
                    if (__builtin_expect(hm != 0, 0)) {
                        uint32_t ds[4];
                        _mm_storeu_si128((__m128i *)ds, vd);
                        unsigned mask = (unsigned)hm;
                        while (mask) {
                            unsigned t = (unsigned)__builtin_ctz(mask);
                            mask &= mask - 1u;
                            Py_ssize_t idx = i + (Py_ssize_t)t;
                            uint32_t d = ds[t], bi = d_vec[idx];
                            if (is_max ? (z[idx] != k0) : (d < bi || k0 > z[idx])) {
                                d_vec[idx] = d;
                                hit_idx[n_hit] = (uint32_t)idx;
                                hit_dst[n_hit++] = k0;
                            }
                        }
                    }
                }
                uint64_t r0 = R_chg[0], r1 = R_chg[1];
                for (; i < U; i++) {
                    uint32_t d = (unsigned)__builtin_popcountll(X[2 * i] ^ r0)
                               + (unsigned)__builtin_popcountll(X[2 * i + 1] ^ r1);
                    uint32_t bi = d_vec[i];
                    if (__builtin_expect(d <= bi, 0) && (is_max ? (z[i] != k0) : (d < bi || k0 > z[i]))) {
                        d_vec[i] = d; hit_idx[n_hit] = (uint32_t)i; hit_dst[n_hit++] = k0;
                    }
                }
                return n_hit;
            }
            uint64_t inv_k[256];
            for (int m = 0; m < changed; m++) inv_k[m] = (uint64_t)(255u - c_idx[m]);
            const __m512i perm_ev = _mm512_setr_epi64(0, 2, 4, 6, 0, 2, 4, 6);
            const __m512i perm_od = _mm512_setr_epi64(1, 3, 5, 7, 1, 3, 5, 7);
            const __m256i v255 = _mm256_set1_epi64x(255);
            Py_ssize_t i = 0;
            for (; i + 4 <= U; i += 4) {
                __m512i vx = _mm512_loadu_si512((const void *)(X + i * 2));
                __m256i vb = _mm256_cvtepu32_epi64(_mm_loadu_si128((const __m128i *)(d_vec + i)));
                int z4i;
                memcpy(&z4i, z + i, 4);
                __m256i vz = _mm256_cvtepu8_epi64(_mm_cvtsi32_si128(z4i));
                __m256i vinit = _mm256_or_si256(_mm256_slli_epi64(vb, 8), _mm256_sub_epi64(v255, vz));
                __m256i vbest = vinit;
                for (int m = 0; m < changed; m++) {
                    __m512i vr = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)(R_chg + (Py_ssize_t)m * 2)));
                    __m512i vp = _mm512_popcnt_epi64(_mm512_xor_si512(vx, vr));
                    __m256i vd = _mm256_add_epi64(
                        _mm512_castsi512_si256(_mm512_permutexvar_epi64(perm_ev, vp)),
                        _mm512_castsi512_si256(_mm512_permutexvar_epi64(perm_od, vp))
                    );
                    __m256i vc = _mm256_or_si256(_mm256_slli_epi64(vd, 8), _mm256_set1_epi64x((long long)inv_k[m]));
                    vbest = _mm256_min_epu64(vbest, vc);
                }
                __mmask8 hm = _mm256_cmpneq_epu64_mask(vbest, vinit);
                if (__builtin_expect(hm != 0, 0)) {
                    uint64_t out[4];
                    _mm256_storeu_si256((__m256i *)out, vbest);
                    unsigned mask = (unsigned)hm;
                    while (mask) {
                        unsigned t = (unsigned)__builtin_ctz(mask);
                        mask &= mask - 1u;
                        Py_ssize_t idx = i + (Py_ssize_t)t;
                        d_vec[idx] = (uint32_t)(out[t] >> 8);
                        hit_idx[n_hit] = (uint32_t)idx;
                        hit_dst[n_hit++] = (uint8_t)(255u - (out[t] & 255u));
                    }
                }
            }
            for (; i < U; i++) {
                uint64_t x0 = X[2 * i], x1 = X[2 * i + 1];
                uint64_t init = ((uint64_t)d_vec[i] << 8) | (uint64_t)(255u - z[i]), best = init;
                for (int m = 0; m < changed; m++) {
                    const uint64_t *r = R_chg + (Py_ssize_t)m * 2;
                    uint64_t d = (uint64_t)(__builtin_popcountll(x0 ^ r[0]) + __builtin_popcountll(x1 ^ r[1]));
                    uint64_t c0 = (d << 8) | inv_k[m];
                    if (c0 < best) best = c0;
                }
                if (__builtin_expect(best < init, 0)) {
                    d_vec[i] = (uint32_t)(best >> 8);
                    hit_idx[n_hit] = (uint32_t)i;
                    hit_dst[n_hit++] = (uint8_t)(255u - (best & 255u));
                }
            }
            return n_hit;
        }
        for (Py_ssize_t i = 0; i < U; i++) {
            uint32_t best = d_vec[i], px = Q > 16 ? pop_X[i] : 0;
            uint8_t old = z[i], dst = old;
            const uint64_t *__restrict xi = X + i * Q;
            for (int m = 0; m < changed; m++) {
                uint8_t k = c_idx[m];
                if (Q > 16) {
                    uint32_t pr = pop_R_chg[m];
                    uint32_t lb = px >= pr ? px - pr : pr - px;
                    if (lb > best || (lb == best && k <= dst)) continue;
                }
                uint32_t d = hapla_dist_lim_avx512(xi, R_chg + (Py_ssize_t)m * Q, Q, best);
                if (d < best || (d == best && k > dst)) { best = d; dst = k; }
            }
            if (dst != old) {
                d_vec[i] = best; hit_idx[n_hit] = (uint32_t)i; hit_dst[n_hit] = dst; n_hit++;
            }
        }
        return n_hit;
    }

    HAPLA_DEF_TRI(avx512, HAPLA_TARGET_AVX512_POPCNT, (unsigned)__builtin_popcountll)
    #endif

    #if HAPLA_PKD_RT_POPCNT
    HAPLA_DEF_BASE(sw, , , hapla_popcount_sw)
    HAPLA_DEF_TRI(sw, , hapla_popcount_sw)
    HAPLA_DEF_BASE(hw, HAPLA_TARGET_POPCNT, HAPLA_TARGET_POPCNT_INL, (unsigned)__builtin_popcountll)
    HAPLA_DEF_TRI(hw, HAPLA_TARGET_POPCNT, (unsigned)__builtin_popcountll)
    #if HAPLA_AVX512_POPCNT
    #define HAPLA_CALL(fn, ...) \
        (hapla_has_avx512_popcnt() ? fn##_avx512(__VA_ARGS__) \
            : (hapla_has_popcnt() ? fn##_hw(__VA_ARGS__) : fn##_sw(__VA_ARGS__)))
    #else
    #define HAPLA_CALL(fn, ...) (hapla_has_popcnt() ? fn##_hw(__VA_ARGS__) : fn##_sw(__VA_ARGS__))
    #endif
    #else
    #if !HAPLA_NEON
    #if HAPLA_POPCNT_NATIVE
    HAPLA_DEF_BASE(nat, , , (unsigned)__builtin_popcountll)
    HAPLA_DEF_TRI(nat, , (unsigned)__builtin_popcountll)
    #else
    HAPLA_DEF_BASE(nat, , , hapla_popcount_sw)
    HAPLA_DEF_TRI(nat, , hapla_popcount_sw)
    #endif
    #else
    HAPLA_DEF_TRI(nat, , (unsigned)__builtin_popcountll)
    #endif
    #if HAPLA_AVX512_POPCNT
    #define HAPLA_CALL(fn, ...) \
        (hapla_has_avx512_popcnt() ? fn##_avx512(__VA_ARGS__) : fn##_nat(__VA_ARGS__))
    #else
    #define HAPLA_CALL(fn, ...) fn##_nat(__VA_ARGS__)
    #endif
    #endif

    #if HAPLA_AVX2 && HAPLA_POPCNT
    #if !(HAPLA_AVX2_NATIVE && HAPLA_POPCNT_NATIVE)
    #define HAPLA_TARGET_AVX2_POP_INL __attribute__((target("avx2,popcnt"), always_inline))
    #define HAPLA_TARGET_AVX2_POP __attribute__((target("avx2,popcnt"), noinline))
    #else
    #define HAPLA_TARGET_AVX2_POP_INL
    #define HAPLA_TARGET_AVX2_POP
    #endif

    HAPLA_TARGET_AVX2_POP_INL
    static inline __m256i hapla_popcnt256_bytes(__m256i v) {
        const __m256i lut = _mm256_setr_epi8(
            0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
            0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4
        );
        const __m256i lm = _mm256_set1_epi8(0x0F);
        __m256i lo = _mm256_and_si256(v, lm);
        __m256i hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), lm);
        return _mm256_add_epi8(_mm256_shuffle_epi8(lut, lo), _mm256_shuffle_epi8(lut, hi));
    }

    HAPLA_TARGET_AVX2_POP_INL
    static inline __m256i hapla_popcnt256_vpshufb(__m256i v) {
        return _mm256_sad_epu8(hapla_popcnt256_bytes(v), _mm256_setzero_si256());
    }

    HAPLA_TARGET_AVX2_POP_INL
    static inline void hapla_csa256(__m256i *h, __m256i *l, __m256i a, __m256i b, __m256i c) {
        __m256i u = _mm256_xor_si256(a, b);
        *h = _mm256_or_si256(_mm256_and_si256(a, b), _mm256_and_si256(u, c));
        *l = _mm256_xor_si256(u, c);
    }

    HAPLA_TARGET_AVX2_POP_INL
    static inline uint32_t hapla_hsum_u64_avx2(__m256i v) {
        __m128i s = _mm_add_epi64(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
        return (uint32_t)_mm_cvtsi128_si32(_mm_add_epi64(s, _mm_unpackhi_epi64(s, s)));
    }

    HAPLA_TARGET_AVX2_POP_INL
    static inline uint32_t hapla_dist_words_avx2(
        const uint64_t *__restrict a, const uint64_t *__restrict b, Py_ssize_t Q
    ) {
        if (Q < 8) {
            uint32_t d = 0;
            for (Py_ssize_t q = 0; q < Q; q++) d += (unsigned)__builtin_popcountll(a[q] ^ b[q]);
            return d;
        }
        __m256i zero = _mm256_setzero_si256();
        __m256i total = zero;
        Py_ssize_t q = 0;
        if (Q >= 32) {
            __m256i ones = zero, twos = zero, fours = zero, eights = zero;
            for (; q + 32 <= Q; q += 32) {
                __m256i x0 = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)(a + q +  0)), _mm256_loadu_si256((const __m256i *)(b + q +  0)));
                __m256i x1 = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)(a + q +  4)), _mm256_loadu_si256((const __m256i *)(b + q +  4)));
                __m256i x2 = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)(a + q +  8)), _mm256_loadu_si256((const __m256i *)(b + q +  8)));
                __m256i x3 = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)(a + q + 12)), _mm256_loadu_si256((const __m256i *)(b + q + 12)));
                __m256i x4 = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)(a + q + 16)), _mm256_loadu_si256((const __m256i *)(b + q + 16)));
                __m256i x5 = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)(a + q + 20)), _mm256_loadu_si256((const __m256i *)(b + q + 20)));
                __m256i x6 = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)(a + q + 24)), _mm256_loadu_si256((const __m256i *)(b + q + 24)));
                __m256i x7 = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)(a + q + 28)), _mm256_loadu_si256((const __m256i *)(b + q + 28)));
                __m256i ta, tb, fa, fb, ea;
                hapla_csa256(&ta, &ones, ones, x0, x1);
                hapla_csa256(&tb, &ones, ones, x2, x3);
                hapla_csa256(&fa, &twos, twos, ta, tb);
                hapla_csa256(&ta, &ones, ones, x4, x5);
                hapla_csa256(&tb, &ones, ones, x6, x7);
                hapla_csa256(&fb, &twos, twos, ta, tb);
                hapla_csa256(&ea, &fours, fours, fa, fb);
                hapla_csa256(&ta, &eights, eights, ea, zero);
                total = _mm256_add_epi64(total, hapla_popcnt256_vpshufb(ta));
            }
            total = _mm256_slli_epi64(total, 4);
            total = _mm256_add_epi64(total, _mm256_slli_epi64(hapla_popcnt256_vpshufb(eights), 3));
            total = _mm256_add_epi64(total, _mm256_slli_epi64(hapla_popcnt256_vpshufb(fours), 2));
            total = _mm256_add_epi64(total, _mm256_slli_epi64(hapla_popcnt256_vpshufb(twos), 1));
            total = _mm256_add_epi64(total, hapla_popcnt256_vpshufb(ones));
        }
        if (q + 4 <= Q) {
            __m256i acc8 = zero;
            for (; q + 4 <= Q; q += 4) {
                __m256i xv = _mm256_xor_si256(
                    _mm256_loadu_si256((const __m256i *)(a + q)),
                    _mm256_loadu_si256((const __m256i *)(b + q))
                );
                acc8 = _mm256_add_epi8(acc8, hapla_popcnt256_bytes(xv));
            }
            total = _mm256_add_epi64(total, _mm256_sad_epu8(acc8, zero));
        }
        uint32_t d = hapla_hsum_u64_avx2(total);
        for (; q < Q; q++) d += (unsigned)__builtin_popcountll(a[q] ^ b[q]);
        return d;
    }

    HAPLA_TARGET_AVX2_POP_INL
    static inline uint32_t hapla_dist_lim_avx2(
        const uint64_t *__restrict a, const uint64_t *__restrict b, Py_ssize_t Q, uint32_t best
    ) {
        if (Q <= 32) return hapla_dist_words_avx2(a, b, Q);
        uint32_t d = 0;
        Py_ssize_t q = 0;
        for (; q + 32 <= Q; q += 32) {
            d += hapla_dist_words_avx2(a + q, b + q, 32);
            if (d > best) return d;
        }
        if (q < Q) d += hapla_dist_words_avx2(a + q, b + q, Q - q);
        return d;
    }

    HAPLA_TARGET_AVX2_POP
    static void hapla_pop_rows_avx2_wide(
        const uint64_t *__restrict X, uint32_t *__restrict pop_X, Py_ssize_t U, Py_ssize_t Q
    ) {
        __m256i zero = _mm256_setzero_si256();
        for (Py_ssize_t i = 0; i < U; i++) {
            const uint64_t *__restrict xi = X + i * Q;
            __m256i total = zero;
            Py_ssize_t q = 0;
            if (Q >= 16) {
                __m256i ones = zero, twos = zero, fours = zero;
                for (; q + 16 <= Q; q += 16) {
                    __m256i ta, tb, fa;
                    hapla_csa256(&ta, &ones, ones, _mm256_loadu_si256((const __m256i *)(xi + q + 0)), _mm256_loadu_si256((const __m256i *)(xi + q + 4)));
                    hapla_csa256(&tb, &ones, ones, _mm256_loadu_si256((const __m256i *)(xi + q + 8)), _mm256_loadu_si256((const __m256i *)(xi + q + 12)));
                    hapla_csa256(&fa, &twos, twos, ta, tb);
                    hapla_csa256(&ta, &fours, fours, fa, zero);
                    total = _mm256_add_epi64(total, hapla_popcnt256_vpshufb(ta));
                }
                total = _mm256_slli_epi64(total, 3);
                total = _mm256_add_epi64(total, _mm256_slli_epi64(hapla_popcnt256_vpshufb(fours), 2));
                total = _mm256_add_epi64(total, _mm256_slli_epi64(hapla_popcnt256_vpshufb(twos), 1));
                total = _mm256_add_epi64(total, hapla_popcnt256_vpshufb(ones));
            }
            if (q + 4 <= Q) {
                __m256i acc8 = zero;
                for (; q + 4 <= Q; q += 4) {
                    acc8 = _mm256_add_epi8(
                        acc8, hapla_popcnt256_bytes(_mm256_loadu_si256((const __m256i *)(xi + q)))
                    );
                }
                total = _mm256_add_epi64(total, _mm256_sad_epu8(acc8, zero));
            }
            uint32_t s = hapla_hsum_u64_avx2(total);
            for (; q < Q; q++) s += (unsigned)__builtin_popcountll(xi[q]);
            pop_X[i] = s;
        }
    }

    HAPLA_TARGET_AVX2_POP
    static uint8_t hapla_best_center_avx2_wide(
        const uint64_t *__restrict x, uint32_t px, const uint64_t *__restrict R_act,
        const uint32_t *__restrict pop_R_act, const uint8_t *__restrict act_idx,
        int n_act, Py_ssize_t Q, uint32_t B, uint32_t *__restrict best_out
    ) {
        uint64_t best = ((uint64_t)(B + 1) << 8) | 255u;
        for (int m = 0; m < n_act; m++) {
            uint32_t bd = (uint32_t)(best >> 8);
            if (Q > 16) {
                uint32_t pr = pop_R_act[m];
                uint32_t lb = px >= pr ? px - pr : pr - px;
                if (lb > bd) continue;
            }
            uint64_t d = (uint64_t)hapla_dist_lim_avx2(x, R_act + (Py_ssize_t)m * Q, Q, bd);
            uint64_t c = (d << 8) | (uint64_t)(255u - act_idx[m]);
            if (c < best) best = c;
        }
        *best_out = (uint32_t)(best >> 8);
        return (uint8_t)(255u - (best & 255u));
    }

    HAPLA_TARGET_AVX2_POP
    static Py_ssize_t hapla_scan_chg_avx2_wide(
        const uint64_t *__restrict X, const uint32_t *__restrict pop_X,
        uint32_t *__restrict d_vec, const uint8_t *__restrict z,
        const uint64_t *__restrict R_chg, const uint32_t *__restrict pop_R_chg,
        const uint8_t *__restrict c_idx, int changed, int is_max,
        uint32_t *__restrict hit_idx, uint8_t *__restrict hit_dst, Py_ssize_t U, Py_ssize_t Q
    ) {
        (void)is_max;
        Py_ssize_t n_hit = 0;
        for (Py_ssize_t i = 0; i < U; i++) {
            uint32_t best = d_vec[i], px = Q > 16 ? pop_X[i] : 0;
            uint8_t old = z[i], dst = old;
            const uint64_t *__restrict xi = X + i * Q;
            for (int m = 0; m < changed; m++) {
                uint8_t k = c_idx[m];
                if (Q > 16) {
                    uint32_t pr = pop_R_chg[m];
                    uint32_t lb = px >= pr ? px - pr : pr - px;
                    if (lb > best || (lb == best && k <= dst)) continue;
                }
                uint32_t d = hapla_dist_lim_avx2(xi, R_chg + (Py_ssize_t)m * Q, Q, best);
                if (d < best || (d == best && k > dst)) { best = d; dst = k; }
            }
            if (dst != old) {
                d_vec[i] = best; hit_idx[n_hit] = (uint32_t)i; hit_dst[n_hit++] = dst;
            }
        }
        return n_hit;
    }
    #endif

    static inline void hapla_pop_rows(
        const uint64_t *X, uint32_t *pop_X, Py_ssize_t U, Py_ssize_t Q
    ) {
        #if HAPLA_AVX2 && HAPLA_POPCNT
        if (Q >= 8 && !hapla_has_avx512_popcnt() && hapla_has_avx2() && hapla_has_popcnt()) {
            hapla_pop_rows_avx2_wide(X, pop_X, U, Q);
            return;
        }
        #endif
        HAPLA_CALL(hapla_pop_rows, X, pop_X, U, Q);
    }
    static inline uint8_t hapla_best_center(
        const uint64_t *x, uint32_t px, const uint64_t *R_act, const uint32_t *pop_R_act,
        const uint8_t *act_idx, int n_act, Py_ssize_t Q, uint32_t B, uint32_t *best_out
    ) {
        #if HAPLA_AVX2 && HAPLA_POPCNT
        if (Q >= 8 && !hapla_has_avx512_popcnt() && hapla_has_avx2() && hapla_has_popcnt()) {
            return hapla_best_center_avx2_wide(x, px, R_act, pop_R_act, act_idx, n_act, Q, B, best_out);
        }
        #endif
        return HAPLA_CALL(hapla_best_center, x, px, R_act, pop_R_act, act_idx, n_act, Q, B, best_out);
    }
    static inline void hapla_best_batch(
        const uint64_t *X, const uint32_t *pts, Py_ssize_t n_pts, const uint64_t *R_act,
        const uint8_t *act_idx, int n_act, uint32_t B, uint32_t *d_vec, uint8_t *out_dst
    ) {
        HAPLA_CALL(hapla_best_batch, X, pts, n_pts, R_act, act_idx, n_act, B, d_vec, out_dst);
    }
    static inline Py_ssize_t hapla_scan_chg(
        const uint64_t *X, const uint32_t *pop_X, uint32_t *d_vec, const uint8_t *z,
        const uint64_t *R_chg, const uint32_t *pop_R_chg, const uint8_t *c_idx, int changed,
        int is_max, uint32_t *hit_idx, uint8_t *hit_dst, Py_ssize_t U, Py_ssize_t Q
    ) {
        #if HAPLA_AVX2 && HAPLA_POPCNT
        if (Q >= 8 && !hapla_has_avx512_popcnt() && hapla_has_avx2() && hapla_has_popcnt()) {
            return hapla_scan_chg_avx2_wide(
                X, pop_X, d_vec, z, R_chg, pop_R_chg, c_idx, changed, is_max, hit_idx, hit_dst, U, Q
            );
        }
        #endif
        return HAPLA_CALL(
            hapla_scan_chg, X, pop_X, d_vec, z, R_chg, pop_R_chg, c_idx, changed, is_max,
            hit_idx, hit_dst, U, Q
        );
    }
    static inline void hapla_update_dcc(
        const uint64_t *R_act, const uint64_t *R_chg, const uint64_t *R_old,
        const uint8_t *act_idx, int n_act, const uint8_t *c_idx, int changed,
        const uint8_t *deact_k, int n_deact, uint32_t *D_cc, Py_ssize_t Q
    ) {
        HAPLA_CALL(
            hapla_update_dcc, R_act, R_chg, R_old, act_idx, n_act, c_idx, changed, deact_k,
            n_deact, D_cc, Q
        );
    }
    static inline Py_ssize_t hapla_shifted_pass1(
        const uint64_t *X, const uint64_t *rk, uint32_t *d_vec, const uint32_t *next_u,
        uint32_t cur, int64_t elkan_lim, Py_ssize_t Q,
        uint32_t *hit_idx, uint32_t *tmp_d0, uint32_t *rmax_out
    ) {
        return HAPLA_CALL(
            hapla_shifted_pass1, X, rk, d_vec, next_u, cur, elkan_lim, Q, hit_idx, tmp_d0, rmax_out
        );
    }
    static inline void hapla_best_tri(
        const uint64_t *X, const uint32_t *pts, const uint32_t *d0s, Py_ssize_t n_pts,
        const uint64_t *r_ref, const uint32_t *dcc_row, const uint64_t *R_act,
        const uint8_t *act_idx, int n_act, int skip_k, Py_ssize_t Q, uint32_t B,
        uint32_t *d_vec, uint8_t *out_dst
    ) {
        HAPLA_CALL(
            hapla_best_tri, X, pts, d0s, n_pts, r_ref, dcc_row, R_act, act_idx, n_act, skip_k,
            Q, B, d_vec, out_dst
        );
    }
    static inline Py_ssize_t hapla_scan_chg_tri(
        const uint64_t *X, uint32_t *d_vec, const uint32_t *head, const uint32_t *next_u,
        const uint32_t *D_cc, const uint64_t *R_chg, const uint8_t *act_idx, int n_act,
        const uint8_t *c_idx, int changed, uint32_t *rad, uint32_t *hit_idx, uint8_t *hit_dst,
        Py_ssize_t Q
    ) {
        return HAPLA_CALL(
            hapla_scan_chg_tri, X, d_vec, head, next_u, D_cc, R_chg, act_idx, n_act,
            c_idx, changed, rad, hit_idx, hit_dst, Q
        );
    }

    static inline int hapla_precedes_c(const uint64_t *a, const uint64_t *b, Py_ssize_t Q) {
        for (Py_ssize_t q = Q - 1; q >= 0; q--) {
            if (a[q] != b[q]) return a[q] < b[q];
        }
        return 0;
    }

    #if HAPLA_AVX512
    HAPLA_TARGET_AVX512
    static uint32_t hapla_max_u32_avx512(const uint32_t *__restrict d, Py_ssize_t U) {
        __m512i m0 = _mm512_setzero_si512(), m1 = _mm512_setzero_si512();
        Py_ssize_t i = 0;
        for (; i + 32 <= U; i += 32) {
            m0 = _mm512_max_epu32(m0, _mm512_loadu_si512((const void *)(d + i)));
            m1 = _mm512_max_epu32(m1, _mm512_loadu_si512((const void *)(d + i + 16)));
        }
        m0 = _mm512_max_epu32(m0, m1);
        for (; i + 16 <= U; i += 16) {
            m0 = _mm512_max_epu32(m0, _mm512_loadu_si512((const void *)(d + i)));
        }
        uint32_t mx = _mm512_reduce_max_epu32(m0);
        for (; i < U; i++) if (d[i] > mx) mx = d[i];
        return mx;
    }

    HAPLA_TARGET_AVX512
    static void hapla_furthest_blk_avx512(
        const uint64_t *__restrict X, const uint32_t *__restrict w,
        const uint32_t *__restrict d, Py_ssize_t beg, Py_ssize_t end,
        Py_ssize_t Q, uint32_t best_d, Py_ssize_t *io_best, uint32_t *io_w
    ) {
        Py_ssize_t best = *io_best, i = beg;
        uint32_t best_w = *io_w;
        __m512i vb = _mm512_set1_epi32((int)best_d);
        for (; i + 16 <= end; i += 16) {
            __mmask16 hm = _mm512_cmpeq_epi32_mask(_mm512_loadu_si512((const void *)(d + i)), vb);
            if (__builtin_expect(hm != 0, 0)) {
                unsigned mask = (unsigned)hm;
                while (mask) {
                    unsigned t = (unsigned)__builtin_ctz(mask);
                    mask &= mask - 1u;
                    Py_ssize_t idx = i + (Py_ssize_t)t;
                    uint32_t wi = w[idx];
                    if (best < 0 || wi > best_w || (wi == best_w && (
                        Q == 1 ? (X[idx] < X[best]) : hapla_precedes_c(X + idx * Q, X + best * Q, Q)
                    ))) {
                        best = idx; best_w = wi;
                    }
                }
            }
        }
        for (; i < end; i++) {
            if (d[i] != best_d) continue;
            uint32_t wi = w[i];
            if (best < 0 || wi > best_w || (wi == best_w && (
                Q == 1 ? (X[i] < X[best]) : hapla_precedes_c(X + i * Q, X + best * Q, Q)
            ))) {
                best = i; best_w = wi;
            }
        }
        *io_best = best;
        *io_w = best_w;
    }
    #endif

    #if HAPLA_AVX2
    HAPLA_TARGET_AVX2
    static uint32_t hapla_max_u32_avx2(const uint32_t *__restrict d, Py_ssize_t U) {
        __m256i m0 = _mm256_setzero_si256(), m1 = _mm256_setzero_si256();
        Py_ssize_t i = 0;
        for (; i + 16 <= U; i += 16) {
            m0 = _mm256_max_epu32(m0, _mm256_loadu_si256((const __m256i *)(d + i)));
            m1 = _mm256_max_epu32(m1, _mm256_loadu_si256((const __m256i *)(d + i + 8)));
        }
        m0 = _mm256_max_epu32(m0, m1);
        for (; i + 8 <= U; i += 8) {
            m0 = _mm256_max_epu32(m0, _mm256_loadu_si256((const __m256i *)(d + i)));
        }
        __m128i lo = _mm_max_epu32(_mm256_castsi256_si128(m0), _mm256_extracti128_si256(m0, 1));
        uint32_t tmp[4];
        _mm_storeu_si128((__m128i *)tmp, lo);
        uint32_t mx = tmp[0] > tmp[1] ? tmp[0] : tmp[1];
        if (tmp[2] > mx) mx = tmp[2];
        if (tmp[3] > mx) mx = tmp[3];
        for (; i < U; i++) if (d[i] > mx) mx = d[i];
        return mx;
    }

    HAPLA_TARGET_AVX2
    static void hapla_furthest_blk_avx2(
        const uint64_t *__restrict X, const uint32_t *__restrict w,
        const uint32_t *__restrict d, Py_ssize_t beg, Py_ssize_t end,
        Py_ssize_t Q, uint32_t best_d, Py_ssize_t *io_best, uint32_t *io_w
    ) {
        Py_ssize_t best = *io_best, i = beg;
        uint32_t best_w = *io_w;
        __m256i vb = _mm256_set1_epi32((int)best_d);
        for (; i + 16 <= end; i += 16) {
            __m256i e0 = _mm256_cmpeq_epi32(_mm256_loadu_si256((const __m256i *)(d + i)), vb);
            __m256i e1 = _mm256_cmpeq_epi32(_mm256_loadu_si256((const __m256i *)(d + i + 8)), vb);
            if (__builtin_expect(_mm256_movemask_epi8(_mm256_or_si256(e0, e1)) != 0, 0)) {
                for (int t = 0; t < 16; t++) {
                    Py_ssize_t idx = i + t;
                    if (d[idx] != best_d) continue;
                    uint32_t wi = w[idx];
                    if (best < 0 || wi > best_w || (wi == best_w && (
                        Q == 1 ? (X[idx] < X[best]) : hapla_precedes_c(X + idx * Q, X + best * Q, Q)
                    ))) {
                        best = idx; best_w = wi;
                    }
                }
            }
        }
        for (; i < end; i++) {
            if (d[i] != best_d) continue;
            uint32_t wi = w[i];
            if (best < 0 || wi > best_w || (wi == best_w && (
                Q == 1 ? (X[i] < X[best]) : hapla_precedes_c(X + i * Q, X + best * Q, Q)
            ))) {
                best = i; best_w = wi;
            }
        }
        *io_best = best;
        *io_w = best_w;
    }
    #endif

    static uint32_t hapla_max_u32(const uint32_t *__restrict d, Py_ssize_t U) {
        #if HAPLA_AVX512
        if (U >= 16 && hapla_has_avx512()) return hapla_max_u32_avx512(d, U);
        #endif
        #if HAPLA_AVX2
        if (U >= 8 && hapla_has_avx2()) return hapla_max_u32_avx2(d, U);
        #endif
        uint32_t mx = 0;
        Py_ssize_t i = 0;
        #if HAPLA_SSE2
        if (U >= 8) {
            __m128i bias = _mm_set1_epi32((int)0x80000000u);
            __m128i m0 = bias, m1 = bias;
            for (; i + 8 <= U; i += 8) {
                __m128i a0 = _mm_xor_si128(_mm_loadu_si128((const __m128i *)(d + i + 0)), bias);
                __m128i a1 = _mm_xor_si128(_mm_loadu_si128((const __m128i *)(d + i + 4)), bias);
                __m128i g0 = _mm_cmpgt_epi32(a0, m0);
                __m128i g1 = _mm_cmpgt_epi32(a1, m1);
                m0 = _mm_or_si128(_mm_and_si128(g0, a0), _mm_andnot_si128(g0, m0));
                m1 = _mm_or_si128(_mm_and_si128(g1, a1), _mm_andnot_si128(g1, m1));
            }
            __m128i g = _mm_cmpgt_epi32(m1, m0);
            m0 = _mm_xor_si128(_mm_or_si128(_mm_and_si128(g, m1), _mm_andnot_si128(g, m0)), bias);
            uint32_t tmp[4];
            _mm_storeu_si128((__m128i *)tmp, m0);
            mx = tmp[0] > tmp[1] ? tmp[0] : tmp[1];
            if (tmp[2] > mx) mx = tmp[2];
            if (tmp[3] > mx) mx = tmp[3];
        }
        #elif HAPLA_NEON
        if (U >= 4) {
            uint32x4_t m0 = vdupq_n_u32(0), m1 = vdupq_n_u32(0);
            uint32x4_t m2 = vdupq_n_u32(0), m3 = vdupq_n_u32(0);
            for (; i + 16 <= U; i += 16) {
                m0 = vmaxq_u32(m0, vld1q_u32(d + i + 0));
                m1 = vmaxq_u32(m1, vld1q_u32(d + i + 4));
                m2 = vmaxq_u32(m2, vld1q_u32(d + i + 8));
                m3 = vmaxq_u32(m3, vld1q_u32(d + i + 12));
            }
            m0 = vmaxq_u32(vmaxq_u32(m0, m1), vmaxq_u32(m2, m3));
            for (; i + 4 <= U; i += 4) m0 = vmaxq_u32(m0, vld1q_u32(d + i));
            mx = vmaxvq_u32(m0);
        }
        #endif
        for (; i < U; i++) if (d[i] > mx) mx = d[i];
        return mx;
    }

    static inline void hapla_furthest_scan_blk(
        const uint64_t *__restrict X, const uint32_t *__restrict w,
        const uint32_t *__restrict d, Py_ssize_t beg, Py_ssize_t end,
        Py_ssize_t Q, uint32_t best_d, Py_ssize_t *io_best, uint32_t *io_w
    ) {
        #if HAPLA_AVX512
        if (end - beg >= 16 && hapla_has_avx512()) {
            hapla_furthest_blk_avx512(X, w, d, beg, end, Q, best_d, io_best, io_w);
            return;
        }
        #endif
        #if HAPLA_AVX2
        if (end - beg >= 16 && hapla_has_avx2()) {
            hapla_furthest_blk_avx2(X, w, d, beg, end, Q, best_d, io_best, io_w);
            return;
        }
        #endif
        Py_ssize_t best = *io_best, i = beg;
        uint32_t best_w = *io_w;
        #if HAPLA_SSE2
        __m128i vb = _mm_set1_epi32((int)best_d);
        for (; i + 16 <= end; i += 16) {
            __m128i e0 = _mm_cmpeq_epi32(_mm_loadu_si128((const __m128i *)(d + i + 0)), vb);
            __m128i e1 = _mm_cmpeq_epi32(_mm_loadu_si128((const __m128i *)(d + i + 4)), vb);
            __m128i e2 = _mm_cmpeq_epi32(_mm_loadu_si128((const __m128i *)(d + i + 8)), vb);
            __m128i e3 = _mm_cmpeq_epi32(_mm_loadu_si128((const __m128i *)(d + i + 12)), vb);
            __m128i any = _mm_or_si128(_mm_or_si128(e0, e1), _mm_or_si128(e2, e3));
            if (__builtin_expect(_mm_movemask_epi8(any) != 0, 0)) {
                for (int t = 0; t < 16; t++) {
                    Py_ssize_t idx = i + t;
                    if (d[idx] != best_d) continue;
                    uint32_t wi = w[idx];
                    if (best < 0 || wi > best_w || (wi == best_w && (
                        Q == 1 ? (X[idx] < X[best]) : hapla_precedes_c(X + idx * Q, X + best * Q, Q)
                    ))) {
                        best = idx; best_w = wi;
                    }
                }
            }
        }
        #elif HAPLA_NEON
        uint32x4_t vb = vdupq_n_u32(best_d);
        for (; i + 16 <= end; i += 16) {
            uint32x4_t e0 = vceqq_u32(vld1q_u32(d + i + 0), vb);
            uint32x4_t e1 = vceqq_u32(vld1q_u32(d + i + 4), vb);
            uint32x4_t e2 = vceqq_u32(vld1q_u32(d + i + 8), vb);
            uint32x4_t e3 = vceqq_u32(vld1q_u32(d + i + 12), vb);
            if (vmaxvq_u32(vorrq_u32(vorrq_u32(e0, e1), vorrq_u32(e2, e3)))) {
                for (int t = 0; t < 16; t++) {
                    Py_ssize_t idx = i + t;
                    if (d[idx] != best_d) continue;
                    uint32_t wi = w[idx];
                    if (best < 0 || wi > best_w || (wi == best_w && (
                        Q == 1 ? (X[idx] < X[best]) : hapla_precedes_c(X + idx * Q, X + best * Q, Q)
                    ))) {
                        best = idx; best_w = wi;
                    }
                }
            }
        }
        #endif
        for (; i < end; i++) {
            if (d[i] != best_d) continue;
            uint32_t wi = w[i];
            if (best < 0 || wi > best_w || (wi == best_w && (
                Q == 1 ? (X[i] < X[best]) : hapla_precedes_c(X + i * Q, X + best * Q, Q)
            ))) {
                best = i; best_w = wi;
            }
        }
        *io_best = best;
        *io_w = best_w;
    }

    static Py_ssize_t hapla_furthest(
        const uint64_t *__restrict X, const uint32_t *__restrict w,
        const uint32_t *__restrict d, Py_ssize_t U, Py_ssize_t Q, uint32_t limit
    ) {
        Py_ssize_t best = -1, i = 0;
        uint32_t best_w = 0;
        #if HAPLA_SSE2 || HAPLA_NEON
        if (U >= 1024) {
            Py_ssize_t blk_sz = (U <= 65536) ? 256 : (((U + 255) / 256 + 15) & ~(Py_ssize_t)15);
            Py_ssize_t n_blk = (U + blk_sz - 1) / blk_sz;
            uint32_t bmax[256];
            uint32_t best_d = 0;
            for (Py_ssize_t b = 0; b < n_blk; b++) {
                Py_ssize_t beg = b * blk_sz;
                Py_ssize_t len = (beg + blk_sz <= U) ? blk_sz : (U - beg);
                uint32_t bm = hapla_max_u32(d + beg, len);
                bmax[b] = bm;
                if (bm > best_d) best_d = bm;
            }
            if (best_d < limit) return -1;
            for (Py_ssize_t b = 0; b < n_blk; b++) {
                if (bmax[b] != best_d) continue;
                Py_ssize_t beg = b * blk_sz;
                Py_ssize_t end = (beg + blk_sz <= U) ? (beg + blk_sz) : U;
                hapla_furthest_scan_blk(X, w, d, beg, end, Q, best_d, &best, &best_w);
            }
            return best;
        }
        if (U >= 32) {
            uint32_t best_d = hapla_max_u32(d, U);
            if (best_d < limit) return -1;
            hapla_furthest_scan_blk(X, w, d, 0, U, Q, best_d, &best, &best_w);
            return best;
        }
        #endif
        uint32_t best_d = limit;
        for (; i < U; i++) {
            uint32_t di = d[i];
            if (di < best_d) continue;
            if (di > best_d || best < 0) {
                best = i; best_d = di; best_w = w[i];
            } else {
                uint32_t wi = w[i];
                if (wi > best_w || (wi == best_w && (
                    Q == 1 ? (X[i] < X[best]) : hapla_precedes_c(X + i * Q, X + best * Q, Q)
                ))) {
                    best = i; best_w = wi;
                }
            }
        }
        return best;
    }

    #if HAPLA_AVX512
    HAPLA_TARGET_AVX512_INL
    static inline __m512i hapla_pack_rows_avx512(
        const uint8_t *__restrict G, Py_ssize_t H, Py_ssize_t j0, Py_ssize_t nr,
        Py_ssize_t h0, Py_ssize_t t, __m512i *vbad
    ) {
        __m512i a0 = _mm512_loadu_si512((const void *)(G + (j0 + 0) * H + h0 + t));
        if (nr == 1) { *vbad = _mm512_or_si512(*vbad, a0); return a0; }
        __m512i a1 = _mm512_loadu_si512((const void *)(G + (j0 + 1) * H + h0 + t));
        __m512i any = _mm512_or_si512(a0, a1);
        __m512i p01 = _mm512_or_si512(a0, _mm512_add_epi8(a1, a1));
        if (nr == 2) { *vbad = _mm512_or_si512(*vbad, any); return p01; }
        __m512i a2 = _mm512_loadu_si512((const void *)(G + (j0 + 2) * H + h0 + t));
        any = _mm512_or_si512(any, a2);
        __m512i p23 = a2;
        if (nr >= 4) {
            __m512i a3 = _mm512_loadu_si512((const void *)(G + (j0 + 3) * H + h0 + t));
            any = _mm512_or_si512(any, a3);
            p23 = _mm512_or_si512(a2, _mm512_add_epi8(a3, a3));
        }
        __m512i p03 = _mm512_or_si512(p01, _mm512_slli_epi16(p23, 2));
        if (nr <= 4) { *vbad = _mm512_or_si512(*vbad, any); return p03; }
        __m512i a4 = _mm512_loadu_si512((const void *)(G + (j0 + 4) * H + h0 + t));
        any = _mm512_or_si512(any, a4);
        __m512i p45 = a4;
        if (nr >= 6) {
            __m512i a5 = _mm512_loadu_si512((const void *)(G + (j0 + 5) * H + h0 + t));
            any = _mm512_or_si512(any, a5);
            p45 = _mm512_or_si512(a4, _mm512_add_epi8(a5, a5));
        }
        __m512i p47 = p45;
        if (nr >= 7) {
            __m512i a6 = _mm512_loadu_si512((const void *)(G + (j0 + 6) * H + h0 + t));
            any = _mm512_or_si512(any, a6);
            __m512i p67 = a6;
            if (nr == 8) {
                __m512i a7 = _mm512_loadu_si512((const void *)(G + (j0 + 7) * H + h0 + t));
                any = _mm512_or_si512(any, a7);
                p67 = _mm512_or_si512(a6, _mm512_add_epi8(a7, a7));
            }
            p47 = _mm512_or_si512(p45, _mm512_slli_epi16(p67, 2));
        }
        *vbad = _mm512_or_si512(*vbad, any);
        return _mm512_or_si512(p03, _mm512_slli_epi16(p47, 4));
    }

    HAPLA_TARGET_AVX512_INL
    static inline void hapla_store_lanes_avx512(uint64_t *__restrict dst, __m512i w) {
        _mm_storeu_si128((__m128i *)(dst +  0), _mm512_castsi512_si128(w));
        _mm_storeu_si128((__m128i *)(dst + 16), _mm512_extracti32x4_epi32(w, 1));
        _mm_storeu_si128((__m128i *)(dst + 32), _mm512_extracti32x4_epi32(w, 2));
        _mm_storeu_si128((__m128i *)(dst + 48), _mm512_extracti32x4_epi32(w, 3));
    }

    HAPLA_TARGET_AVX512_INL
    static inline void hapla_transpose64_avx512(const __m512i b[8], Py_ssize_t nb, uint64_t *__restrict out) {
        if (nb == 1) {
            __m128i l0 = _mm512_castsi512_si128(b[0]);
            __m128i l1 = _mm512_extracti32x4_epi32(b[0], 1);
            __m128i l2 = _mm512_extracti32x4_epi32(b[0], 2);
            __m128i l3 = _mm512_extracti32x4_epi32(b[0], 3);
            _mm512_storeu_si512((void *)(out +  0), _mm512_cvtepu8_epi64(l0));
            _mm512_storeu_si512((void *)(out +  8), _mm512_cvtepu8_epi64(_mm_srli_si128(l0, 8)));
            _mm512_storeu_si512((void *)(out + 16), _mm512_cvtepu8_epi64(l1));
            _mm512_storeu_si512((void *)(out + 24), _mm512_cvtepu8_epi64(_mm_srli_si128(l1, 8)));
            _mm512_storeu_si512((void *)(out + 32), _mm512_cvtepu8_epi64(l2));
            _mm512_storeu_si512((void *)(out + 40), _mm512_cvtepu8_epi64(_mm_srli_si128(l2, 8)));
            _mm512_storeu_si512((void *)(out + 48), _mm512_cvtepu8_epi64(l3));
            _mm512_storeu_si512((void *)(out + 56), _mm512_cvtepu8_epi64(_mm_srli_si128(l3, 8)));
            return;
        }
        __m512i u01_0 = _mm512_unpacklo_epi8(b[0], b[1]);
        __m512i u01_1 = _mm512_unpackhi_epi8(b[0], b[1]);
        __m512i u23_0 = _mm512_unpacklo_epi8(b[2], b[3]);
        __m512i u23_1 = _mm512_unpackhi_epi8(b[2], b[3]);
        __m512i u45_0 = _mm512_unpacklo_epi8(b[4], b[5]);
        __m512i u45_1 = _mm512_unpackhi_epi8(b[4], b[5]);
        __m512i u67_0 = _mm512_unpacklo_epi8(b[6], b[7]);
        __m512i u67_1 = _mm512_unpackhi_epi8(b[6], b[7]);
        __m512i q03_0 = _mm512_unpacklo_epi16(u01_0, u23_0);
        __m512i q03_1 = _mm512_unpackhi_epi16(u01_0, u23_0);
        __m512i q03_2 = _mm512_unpacklo_epi16(u01_1, u23_1);
        __m512i q03_3 = _mm512_unpackhi_epi16(u01_1, u23_1);
        __m512i q47_0 = _mm512_unpacklo_epi16(u45_0, u67_0);
        __m512i q47_1 = _mm512_unpackhi_epi16(u45_0, u67_0);
        __m512i q47_2 = _mm512_unpacklo_epi16(u45_1, u67_1);
        __m512i q47_3 = _mm512_unpackhi_epi16(u45_1, u67_1);
        hapla_store_lanes_avx512(out +  0, _mm512_unpacklo_epi32(q03_0, q47_0));
        hapla_store_lanes_avx512(out +  2, _mm512_unpackhi_epi32(q03_0, q47_0));
        hapla_store_lanes_avx512(out +  4, _mm512_unpacklo_epi32(q03_1, q47_1));
        hapla_store_lanes_avx512(out +  6, _mm512_unpackhi_epi32(q03_1, q47_1));
        hapla_store_lanes_avx512(out +  8, _mm512_unpacklo_epi32(q03_2, q47_2));
        hapla_store_lanes_avx512(out + 10, _mm512_unpackhi_epi32(q03_2, q47_2));
        hapla_store_lanes_avx512(out + 12, _mm512_unpacklo_epi32(q03_3, q47_3));
        hapla_store_lanes_avx512(out + 14, _mm512_unpackhi_epi32(q03_3, q47_3));
    }

    HAPLA_TARGET_AVX512
    static int hapla_pack_word_complete_avx512(
        const uint8_t *__restrict G, Py_ssize_t H, Py_ssize_t j_beg, Py_ssize_t bits,
        Py_ssize_t h0, Py_ssize_t T, uint64_t *__restrict out
    ) {
        uint8_t bad = 0;
        Py_ssize_t nb = (bits + 7) >> 3;
        __m512i vbad = _mm512_setzero_si512();
        const __m512i zero = _mm512_setzero_si512();
        const __m512i vfe = _mm512_set1_epi8((char)0xFEu);
        Py_ssize_t t = 0;
        for (; t + 64 <= T; t += 64) {
            __m512i b[8];
            for (Py_ssize_t g = 0; g < nb; g++) {
                Py_ssize_t nr = bits - (g << 3);
                if (nr > 8) nr = 8;
                b[g] = hapla_pack_rows_avx512(G, H, j_beg + (g << 3), nr, h0, t, &vbad);
            }
            for (Py_ssize_t g = nb; g < 8; g++) b[g] = zero;
            hapla_transpose64_avx512(b, nb, out + t);
        }
        for (; t < T; t++) {
            uint64_t w = 0;
            uint8_t any = 0;
            for (Py_ssize_t j = 0; j < bits; j++) {
                uint8_t v = G[(j_beg + j) * H + h0 + t];
                any |= v;
                w |= (uint64_t)(v & 1u) << j;
            }
            bad |= (uint8_t)(any & 0xFEu);
            out[t] = w;
        }
        if (_mm512_test_epi8_mask(vbad, vfe) != 0) bad = 1;
        return bad != 0;
    }

    HAPLA_TARGET_AVX512
    static int hapla_pack_b8_u8_avx512(
        const uint8_t *__restrict G, Py_ssize_t H, Py_ssize_t bits, uint8_t *__restrict out
    ) {
        __m512i vbad = _mm512_setzero_si512();
        const __m512i vfe = _mm512_set1_epi8((char)0xFEu);
        Py_ssize_t h = 0;
        for (; h + 64 <= H; h += 64) {
            _mm512_storeu_si512((void *)(out + h), hapla_pack_rows_avx512(G, H, 0, bits, 0, h, &vbad));
        }
        uint8_t bad = (_mm512_test_epi8_mask(vbad, vfe) != 0);
        for (; h < H; h++) {
            uint8_t v = 0, any = 0;
            for (Py_ssize_t b = 0; b < bits; b++) {
                uint8_t x = G[b * H + h];
                any |= x;
                v |= (uint8_t)((x & 1u) << b);
            }
            bad |= (uint8_t)((any & 0xFEu) != 0);
            out[h] = v;
        }
        return bad != 0;
    }

    HAPLA_TARGET_AVX512
    static int hapla_pack_b16_u16_avx512(
        const uint8_t *__restrict G, Py_ssize_t H, Py_ssize_t bits, uint16_t *__restrict out
    ) {
        __m512i vbad = _mm512_setzero_si512();
        const __m512i vfe = _mm512_set1_epi8((char)0xFEu);
        const __m512i p_lo = _mm512_setr_epi64(0, 1, 8, 9, 2, 3, 10, 11);
        const __m512i p_hi = _mm512_setr_epi64(4, 5, 12, 13, 6, 7, 14, 15);
        Py_ssize_t hi_nr = bits - 8;
        Py_ssize_t h = 0;
        for (; h + 64 <= H; h += 64) {
            __m512i lo = hapla_pack_rows_avx512(G, H, 0, 8, 0, h, &vbad);
            __m512i hi = hapla_pack_rows_avx512(G, H, 8, hi_nr, 0, h, &vbad);
            __m512i u_lo = _mm512_unpacklo_epi8(lo, hi);
            __m512i u_hi = _mm512_unpackhi_epi8(lo, hi);
            _mm512_storeu_si512((void *)(out + h +  0), _mm512_permutex2var_epi64(u_lo, p_lo, u_hi));
            _mm512_storeu_si512((void *)(out + h + 32), _mm512_permutex2var_epi64(u_lo, p_hi, u_hi));
        }
        uint8_t bad = (_mm512_test_epi8_mask(vbad, vfe) != 0);
        for (; h < H; h++) {
            uint16_t v = 0;
            uint8_t any = 0;
            for (Py_ssize_t b = 0; b < bits; b++) {
                uint8_t x = G[b * H + h];
                any |= x;
                v |= (uint16_t)(x & 1u) << b;
            }
            bad |= (uint8_t)((any & 0xFEu) != 0);
            out[h] = v;
        }
        return bad != 0;
    }

    HAPLA_TARGET_AVX512
    static int hapla_pack_word_missing_avx512(
        const uint8_t *__restrict G, Py_ssize_t H, Py_ssize_t j_beg, Py_ssize_t bits,
        Py_ssize_t h0, Py_ssize_t T, uint64_t *__restrict out,
        uint64_t *__restrict mask_out, uint8_t *__restrict miss_flag
    ) {
        int bad = 0;
        Py_ssize_t nb = (bits + 7) >> 3;
        const __m512i zero = _mm512_setzero_si512();
        const __m512i vfe = _mm512_set1_epi8((char)0xFEu);
        const __m512i vff = _mm512_set1_epi8((char)0xFFu);
        const __m512i v1 = _mm512_set1_epi8(1);
        Py_ssize_t t = 0;
        for (; t + 64 <= T; t += 64) {
            __m512i b[8], mb[8];
            __m512i vmiss_all = zero;
            int any_m = 0;
            for (Py_ssize_t g = 0; g < nb; g++) {
                Py_ssize_t nr = bits - (g << 3);
                if (nr > 8) nr = 8;
                __m512i vany = zero;
                __m512i pg = hapla_pack_rows_avx512(G, H, j_beg + (g << 3), nr, h0, t, &vany);
                if (__builtin_expect(_mm512_test_epi8_mask(vany, vfe) == 0, 1)) {
                    b[g] = pg;
                    mb[g] = zero;
                } else {
                    any_m = 1;
                    __m512i x_acc = zero, m_acc = zero;
                    for (Py_ssize_t r = 0; r < nr; r++) {
                        __m512i vr = _mm512_loadu_si512((const void *)(G + (j_beg + (g << 3) + r) * H + h0 + t));
                        __mmask64 is_ff = _mm512_cmpeq_epi8_mask(vr, vff);
                        __mmask64 hi = _mm512_test_epi8_mask(vr, vfe);
                        if (hi & ~is_ff) bad = 1;
                        __m512i c = _mm512_maskz_mov_epi8((__mmask64)~is_ff, vr);
                        __m512i m = _mm512_maskz_mov_epi8(is_ff, v1);
                        vmiss_all = _mm512_or_si512(vmiss_all, m);
                        if (r == 0) { x_acc = c; m_acc = m; }
                        else {
                            x_acc = _mm512_or_si512(x_acc, _mm512_slli_epi16(c, (unsigned int)r));
                            m_acc = _mm512_or_si512(m_acc, _mm512_slli_epi16(m, (unsigned int)r));
                        }
                    }
                    b[g] = x_acc;
                    mb[g] = m_acc;
                }
            }
            for (Py_ssize_t g = nb; g < 8; g++) { b[g] = zero; mb[g] = zero; }
            hapla_transpose64_avx512(b, nb, out + t);
            if (mask_out != NULL) {
                if (any_m) hapla_transpose64_avx512(mb, nb, mask_out + t);
                else memset(mask_out + t, 0, 64 * sizeof(uint64_t));
            }
            if (any_m && miss_flag != NULL) {
                __m512i prev = _mm512_loadu_si512((const void *)(miss_flag + t));
                _mm512_storeu_si512((void *)(miss_flag + t), _mm512_or_si512(prev, vmiss_all));
            }
        }
        for (; t < T; t++) {
            uint64_t xw = 0, mw = 0;
            for (Py_ssize_t j = 0; j < bits; j++) {
                uint8_t v = G[(j_beg + j) * H + h0 + t];
                if (v <= 1u) xw |= (uint64_t)v << j;
                else if (v == 255u) {
                    mw |= 1ULL << j;
                    if (miss_flag != NULL) miss_flag[t] = 1;
                } else bad = 1;
            }
            out[t] = xw;
            if (mask_out != NULL) mask_out[t] = mw;
        }
        return bad;
    }
    #endif

    #if HAPLA_AVX2
    HAPLA_TARGET_AVX2_INL
    static inline __m256i hapla_pack_rows_avx2(
        const uint8_t *__restrict G, Py_ssize_t H, Py_ssize_t j0, Py_ssize_t nr,
        Py_ssize_t h0, Py_ssize_t t, __m256i *vbad
    ) {
        __m256i a0 = _mm256_loadu_si256((const __m256i *)(G + (j0 + 0) * H + h0 + t));
        if (nr == 1) { *vbad = _mm256_or_si256(*vbad, a0); return a0; }
        __m256i a1 = _mm256_loadu_si256((const __m256i *)(G + (j0 + 1) * H + h0 + t));
        __m256i any = _mm256_or_si256(a0, a1);
        __m256i p01 = _mm256_or_si256(a0, _mm256_add_epi8(a1, a1));
        if (nr == 2) { *vbad = _mm256_or_si256(*vbad, any); return p01; }
        __m256i a2 = _mm256_loadu_si256((const __m256i *)(G + (j0 + 2) * H + h0 + t));
        any = _mm256_or_si256(any, a2);
        __m256i p23 = a2;
        if (nr >= 4) {
            __m256i a3 = _mm256_loadu_si256((const __m256i *)(G + (j0 + 3) * H + h0 + t));
            any = _mm256_or_si256(any, a3);
            p23 = _mm256_or_si256(a2, _mm256_add_epi8(a3, a3));
        }
        __m256i p03 = _mm256_or_si256(p01, _mm256_slli_epi16(p23, 2));
        if (nr <= 4) { *vbad = _mm256_or_si256(*vbad, any); return p03; }
        __m256i a4 = _mm256_loadu_si256((const __m256i *)(G + (j0 + 4) * H + h0 + t));
        any = _mm256_or_si256(any, a4);
        __m256i p45 = a4;
        if (nr >= 6) {
            __m256i a5 = _mm256_loadu_si256((const __m256i *)(G + (j0 + 5) * H + h0 + t));
            any = _mm256_or_si256(any, a5);
            p45 = _mm256_or_si256(a4, _mm256_add_epi8(a5, a5));
        }
        __m256i p47 = p45;
        if (nr >= 7) {
            __m256i a6 = _mm256_loadu_si256((const __m256i *)(G + (j0 + 6) * H + h0 + t));
            any = _mm256_or_si256(any, a6);
            __m256i p67 = a6;
            if (nr == 8) {
                __m256i a7 = _mm256_loadu_si256((const __m256i *)(G + (j0 + 7) * H + h0 + t));
                any = _mm256_or_si256(any, a7);
                p67 = _mm256_or_si256(a6, _mm256_add_epi8(a7, a7));
            }
            p47 = _mm256_or_si256(p45, _mm256_slli_epi16(p67, 2));
        }
        *vbad = _mm256_or_si256(*vbad, any);
        return _mm256_or_si256(p03, _mm256_slli_epi16(p47, 4));
    }

    HAPLA_TARGET_AVX2_INL
    static inline void hapla_store_lanes_avx2(uint64_t *__restrict dst, __m256i w) {
        _mm_storeu_si128((__m128i *)(dst +  0), _mm256_castsi256_si128(w));
        _mm_storeu_si128((__m128i *)(dst + 16), _mm256_extracti128_si256(w, 1));
    }

    HAPLA_TARGET_AVX2_INL
    static inline void hapla_transpose32_avx2(const __m256i b[8], Py_ssize_t nb, uint64_t *__restrict out) {
        if (nb == 1) {
            __m128i l0 = _mm256_castsi256_si128(b[0]);
            __m128i l1 = _mm256_extracti128_si256(b[0], 1);
            _mm256_storeu_si256((__m256i *)(out +  0), _mm256_cvtepu8_epi64(l0));
            _mm256_storeu_si256((__m256i *)(out +  4), _mm256_cvtepu8_epi64(_mm_srli_si128(l0, 4)));
            _mm256_storeu_si256((__m256i *)(out +  8), _mm256_cvtepu8_epi64(_mm_srli_si128(l0, 8)));
            _mm256_storeu_si256((__m256i *)(out + 12), _mm256_cvtepu8_epi64(_mm_srli_si128(l0, 12)));
            _mm256_storeu_si256((__m256i *)(out + 16), _mm256_cvtepu8_epi64(l1));
            _mm256_storeu_si256((__m256i *)(out + 20), _mm256_cvtepu8_epi64(_mm_srli_si128(l1, 4)));
            _mm256_storeu_si256((__m256i *)(out + 24), _mm256_cvtepu8_epi64(_mm_srli_si128(l1, 8)));
            _mm256_storeu_si256((__m256i *)(out + 28), _mm256_cvtepu8_epi64(_mm_srli_si128(l1, 12)));
            return;
        }
        __m256i u01_0 = _mm256_unpacklo_epi8(b[0], b[1]);
        __m256i u01_1 = _mm256_unpackhi_epi8(b[0], b[1]);
        __m256i u23_0 = _mm256_unpacklo_epi8(b[2], b[3]);
        __m256i u23_1 = _mm256_unpackhi_epi8(b[2], b[3]);
        __m256i u45_0 = _mm256_unpacklo_epi8(b[4], b[5]);
        __m256i u45_1 = _mm256_unpackhi_epi8(b[4], b[5]);
        __m256i u67_0 = _mm256_unpacklo_epi8(b[6], b[7]);
        __m256i u67_1 = _mm256_unpackhi_epi8(b[6], b[7]);
        __m256i q03_0 = _mm256_unpacklo_epi16(u01_0, u23_0);
        __m256i q03_1 = _mm256_unpackhi_epi16(u01_0, u23_0);
        __m256i q03_2 = _mm256_unpacklo_epi16(u01_1, u23_1);
        __m256i q03_3 = _mm256_unpackhi_epi16(u01_1, u23_1);
        __m256i q47_0 = _mm256_unpacklo_epi16(u45_0, u67_0);
        __m256i q47_1 = _mm256_unpackhi_epi16(u45_0, u67_0);
        __m256i q47_2 = _mm256_unpacklo_epi16(u45_1, u67_1);
        __m256i q47_3 = _mm256_unpackhi_epi16(u45_1, u67_1);
        hapla_store_lanes_avx2(out +  0, _mm256_unpacklo_epi32(q03_0, q47_0));
        hapla_store_lanes_avx2(out +  2, _mm256_unpackhi_epi32(q03_0, q47_0));
        hapla_store_lanes_avx2(out +  4, _mm256_unpacklo_epi32(q03_1, q47_1));
        hapla_store_lanes_avx2(out +  6, _mm256_unpackhi_epi32(q03_1, q47_1));
        hapla_store_lanes_avx2(out +  8, _mm256_unpacklo_epi32(q03_2, q47_2));
        hapla_store_lanes_avx2(out + 10, _mm256_unpackhi_epi32(q03_2, q47_2));
        hapla_store_lanes_avx2(out + 12, _mm256_unpacklo_epi32(q03_3, q47_3));
        hapla_store_lanes_avx2(out + 14, _mm256_unpackhi_epi32(q03_3, q47_3));
    }

    HAPLA_TARGET_AVX2
    static int hapla_pack_word_complete_avx2(
        const uint8_t *__restrict G, Py_ssize_t H, Py_ssize_t j_beg, Py_ssize_t bits,
        Py_ssize_t h0, Py_ssize_t T, uint64_t *__restrict out
    ) {
        uint8_t bad = 0;
        Py_ssize_t nb = (bits + 7) >> 3;
        __m256i vbad = _mm256_setzero_si256();
        const __m256i zero = _mm256_setzero_si256();
        const __m256i vfe = _mm256_set1_epi8((char)0xFEu);
        Py_ssize_t t = 0;
        for (; t + 32 <= T; t += 32) {
            __m256i b[8];
            for (Py_ssize_t g = 0; g < nb; g++) {
                Py_ssize_t nr = bits - (g << 3);
                if (nr > 8) nr = 8;
                b[g] = hapla_pack_rows_avx2(G, H, j_beg + (g << 3), nr, h0, t, &vbad);
            }
            for (Py_ssize_t g = nb; g < 8; g++) b[g] = zero;
            hapla_transpose32_avx2(b, nb, out + t);
        }
        for (; t < T; t++) {
            uint64_t w = 0;
            uint8_t any = 0;
            for (Py_ssize_t j = 0; j < bits; j++) {
                uint8_t v = G[(j_beg + j) * H + h0 + t];
                any |= v;
                w |= (uint64_t)(v & 1u) << j;
            }
            bad |= (uint8_t)(any & 0xFEu);
            out[t] = w;
        }
        if (!_mm256_testz_si256(vbad, vfe)) bad = 1;
        return bad != 0;
    }

    HAPLA_TARGET_AVX2
    static int hapla_pack_b8_u8_avx2(
        const uint8_t *__restrict G, Py_ssize_t H, Py_ssize_t bits, uint8_t *__restrict out
    ) {
        __m256i vbad = _mm256_setzero_si256();
        const __m256i vfe = _mm256_set1_epi8((char)0xFEu);
        Py_ssize_t h = 0;
        for (; h + 32 <= H; h += 32) {
            _mm256_storeu_si256((__m256i *)(out + h), hapla_pack_rows_avx2(G, H, 0, bits, 0, h, &vbad));
        }
        uint8_t bad = (!_mm256_testz_si256(vbad, vfe));
        for (; h < H; h++) {
            uint8_t v = 0, any = 0;
            for (Py_ssize_t b = 0; b < bits; b++) {
                uint8_t x = G[b * H + h];
                any |= x;
                v |= (uint8_t)((x & 1u) << b);
            }
            bad |= (uint8_t)((any & 0xFEu) != 0);
            out[h] = v;
        }
        return bad != 0;
    }

    HAPLA_TARGET_AVX2
    static int hapla_pack_b16_u16_avx2(
        const uint8_t *__restrict G, Py_ssize_t H, Py_ssize_t bits, uint16_t *__restrict out
    ) {
        __m256i vbad = _mm256_setzero_si256();
        const __m256i vfe = _mm256_set1_epi8((char)0xFEu);
        Py_ssize_t hi_nr = bits - 8;
        Py_ssize_t h = 0;
        for (; h + 32 <= H; h += 32) {
            __m256i lo = hapla_pack_rows_avx2(G, H, 0, 8, 0, h, &vbad);
            __m256i hi = hapla_pack_rows_avx2(G, H, 8, hi_nr, 0, h, &vbad);
            __m256i u_lo = _mm256_unpacklo_epi8(lo, hi);
            __m256i u_hi = _mm256_unpackhi_epi8(lo, hi);
            _mm256_storeu_si256((__m256i *)(out + h), _mm256_permute2x128_si256(u_lo, u_hi, 0x20));
            _mm256_storeu_si256((__m256i *)(out + h + 16), _mm256_permute2x128_si256(u_lo, u_hi, 0x31));
        }
        uint8_t bad = (!_mm256_testz_si256(vbad, vfe));
        for (; h < H; h++) {
            uint16_t v = 0;
            uint8_t any = 0;
            for (Py_ssize_t b = 0; b < bits; b++) {
                uint8_t x = G[b * H + h];
                any |= x;
                v |= (uint16_t)(x & 1u) << b;
            }
            bad |= (uint8_t)((any & 0xFEu) != 0);
            out[h] = v;
        }
        return bad != 0;
    }

    HAPLA_TARGET_AVX2
    static int hapla_pack_word_missing_avx2(
        const uint8_t *__restrict G, Py_ssize_t H, Py_ssize_t j_beg, Py_ssize_t bits,
        Py_ssize_t h0, Py_ssize_t T, uint64_t *__restrict out,
        uint64_t *__restrict mask_out, uint8_t *__restrict miss_flag
    ) {
        int bad = 0;
        Py_ssize_t nb = (bits + 7) >> 3;
        const __m256i zero = _mm256_setzero_si256();
        const __m256i vfe = _mm256_set1_epi8((char)0xFEu);
        const __m256i vff = _mm256_set1_epi8((char)0xFFu);
        const __m256i v1 = _mm256_set1_epi8(1);
        __m256i vbad_all = zero;
        Py_ssize_t t = 0;
        for (; t + 32 <= T; t += 32) {
            __m256i b[8], mb[8];
            __m256i vmiss_all = zero;
            int any_m = 0;
            for (Py_ssize_t g = 0; g < nb; g++) {
                Py_ssize_t nr = bits - (g << 3);
                if (nr > 8) nr = 8;
                __m256i vany = zero;
                __m256i pg = hapla_pack_rows_avx2(G, H, j_beg + (g << 3), nr, h0, t, &vany);
                if (__builtin_expect(_mm256_testz_si256(vany, vfe), 1)) {
                    b[g] = pg;
                    mb[g] = zero;
                } else {
                    any_m = 1;
                    __m256i x_acc = zero, m_acc = zero;
                    for (Py_ssize_t r = 0; r < nr; r++) {
                        __m256i vr = _mm256_loadu_si256((const __m256i *)(G + (j_beg + (g << 3) + r) * H + h0 + t));
                        __m256i is_ff = _mm256_cmpeq_epi8(vr, vff);
                        vbad_all = _mm256_or_si256(vbad_all, _mm256_andnot_si256(is_ff, _mm256_and_si256(vr, vfe)));
                        __m256i c = _mm256_andnot_si256(is_ff, vr);
                        __m256i m = _mm256_and_si256(is_ff, v1);
                        vmiss_all = _mm256_or_si256(vmiss_all, m);
                        if (r == 0) { x_acc = c; m_acc = m; }
                        else {
                            x_acc = _mm256_or_si256(x_acc, _mm256_slli_epi16(c, (int)r));
                            m_acc = _mm256_or_si256(m_acc, _mm256_slli_epi16(m, (int)r));
                        }
                    }
                    b[g] = x_acc;
                    mb[g] = m_acc;
                }
            }
            for (Py_ssize_t g = nb; g < 8; g++) { b[g] = zero; mb[g] = zero; }
            hapla_transpose32_avx2(b, nb, out + t);
            if (mask_out != NULL) {
                if (any_m) hapla_transpose32_avx2(mb, nb, mask_out + t);
                else memset(mask_out + t, 0, 32 * sizeof(uint64_t));
            }
            if (any_m && miss_flag != NULL) {
                __m256i prev = _mm256_loadu_si256((const __m256i *)(miss_flag + t));
                _mm256_storeu_si256((__m256i *)(miss_flag + t), _mm256_or_si256(prev, vmiss_all));
            }
        }
        if (!_mm256_testz_si256(vbad_all, vbad_all)) bad = 1;
        for (; t < T; t++) {
            uint64_t xw = 0, mw = 0;
            for (Py_ssize_t j = 0; j < bits; j++) {
                uint8_t v = G[(j_beg + j) * H + h0 + t];
                if (v <= 1u) xw |= (uint64_t)v << j;
                else if (v == 255u) {
                    mw |= 1ULL << j;
                    if (miss_flag != NULL) miss_flag[t] = 1;
                } else bad = 1;
            }
            out[t] = xw;
            if (mask_out != NULL) mask_out[t] = mw;
        }
        return bad;
    }
    #endif

    #if HAPLA_NEON
    static inline uint8x16_t hapla_pack_rows_neon(
        const uint8_t *__restrict G, Py_ssize_t H, Py_ssize_t j0, Py_ssize_t nr,
        Py_ssize_t h0, Py_ssize_t t, uint8x16_t *vbad
    ) {
        uint8x16_t a0 = vld1q_u8(G + (j0 + 0) * H + h0 + t);
        if (nr == 1) { *vbad = vorrq_u8(*vbad, a0); return a0; }
        uint8x16_t a1 = vld1q_u8(G + (j0 + 1) * H + h0 + t);
        uint8x16_t any = vorrq_u8(a0, a1);
        uint8x16_t p01 = vsliq_n_u8(a0, a1, 1);
        if (nr == 2) { *vbad = vorrq_u8(*vbad, any); return p01; }
        uint8x16_t a2 = vld1q_u8(G + (j0 + 2) * H + h0 + t);
        any = vorrq_u8(any, a2);
        uint8x16_t p23 = a2;
        if (nr >= 4) {
            uint8x16_t a3 = vld1q_u8(G + (j0 + 3) * H + h0 + t);
            any = vorrq_u8(any, a3);
            p23 = vsliq_n_u8(a2, a3, 1);
        }
        uint8x16_t p03 = vsliq_n_u8(p01, p23, 2);
        if (nr <= 4) { *vbad = vorrq_u8(*vbad, any); return p03; }
        uint8x16_t a4 = vld1q_u8(G + (j0 + 4) * H + h0 + t);
        any = vorrq_u8(any, a4);
        uint8x16_t p45 = a4;
        if (nr >= 6) {
            uint8x16_t a5 = vld1q_u8(G + (j0 + 5) * H + h0 + t);
            any = vorrq_u8(any, a5);
            p45 = vsliq_n_u8(a4, a5, 1);
        }
        uint8x16_t p47 = p45;
        if (nr >= 7) {
            uint8x16_t a6 = vld1q_u8(G + (j0 + 6) * H + h0 + t);
            any = vorrq_u8(any, a6);
            uint8x16_t p67 = a6;
            if (nr == 8) {
                uint8x16_t a7 = vld1q_u8(G + (j0 + 7) * H + h0 + t);
                any = vorrq_u8(any, a7);
                p67 = vsliq_n_u8(a6, a7, 1);
            }
            p47 = vsliq_n_u8(p45, p67, 2);
        }
        *vbad = vorrq_u8(*vbad, any);
        return vsliq_n_u8(p03, p47, 4);
    }

    static inline void hapla_transpose16_neon(const uint8x16_t b[8], Py_ssize_t nb, uint64_t *__restrict out) {
        if (nb == 1) {
            uint16x8_t w0 = vmovl_u8(vget_low_u8(b[0]));
            uint16x8_t w1 = vmovl_high_u8(b[0]);
            uint32x4_t d0 = vmovl_u16(vget_low_u16(w0)), d1 = vmovl_high_u16(w0);
            uint32x4_t d2 = vmovl_u16(vget_low_u16(w1)), d3 = vmovl_high_u16(w1);
            vst1q_u64(out +  0, vmovl_u32(vget_low_u32(d0)));
            vst1q_u64(out +  2, vmovl_high_u32(d0));
            vst1q_u64(out +  4, vmovl_u32(vget_low_u32(d1)));
            vst1q_u64(out +  6, vmovl_high_u32(d1));
            vst1q_u64(out +  8, vmovl_u32(vget_low_u32(d2)));
            vst1q_u64(out + 10, vmovl_high_u32(d2));
            vst1q_u64(out + 12, vmovl_u32(vget_low_u32(d3)));
            vst1q_u64(out + 14, vmovl_high_u32(d3));
            return;
        }
        uint16x8_t u01_0 = vreinterpretq_u16_u8(vzip1q_u8(b[0], b[1]));
        uint16x8_t u01_1 = vreinterpretq_u16_u8(vzip2q_u8(b[0], b[1]));
        if (nb == 2) {
            uint32x4_t d0 = vmovl_u16(vget_low_u16(u01_0)), d1 = vmovl_high_u16(u01_0);
            uint32x4_t d2 = vmovl_u16(vget_low_u16(u01_1)), d3 = vmovl_high_u16(u01_1);
            vst1q_u64(out +  0, vmovl_u32(vget_low_u32(d0)));
            vst1q_u64(out +  2, vmovl_high_u32(d0));
            vst1q_u64(out +  4, vmovl_u32(vget_low_u32(d1)));
            vst1q_u64(out +  6, vmovl_high_u32(d1));
            vst1q_u64(out +  8, vmovl_u32(vget_low_u32(d2)));
            vst1q_u64(out + 10, vmovl_high_u32(d2));
            vst1q_u64(out + 12, vmovl_u32(vget_low_u32(d3)));
            vst1q_u64(out + 14, vmovl_high_u32(d3));
            return;
        }
        uint16x8_t u23_0 = vreinterpretq_u16_u8(vzip1q_u8(b[2], b[3]));
        uint16x8_t u23_1 = vreinterpretq_u16_u8(vzip2q_u8(b[2], b[3]));
        uint32x4_t q03_0 = vreinterpretq_u32_u16(vzip1q_u16(u01_0, u23_0));
        uint32x4_t q03_1 = vreinterpretq_u32_u16(vzip2q_u16(u01_0, u23_0));
        uint32x4_t q03_2 = vreinterpretq_u32_u16(vzip1q_u16(u01_1, u23_1));
        uint32x4_t q03_3 = vreinterpretq_u32_u16(vzip2q_u16(u01_1, u23_1));
        if (nb <= 4) {
            vst1q_u64(out +  0, vmovl_u32(vget_low_u32(q03_0)));
            vst1q_u64(out +  2, vmovl_high_u32(q03_0));
            vst1q_u64(out +  4, vmovl_u32(vget_low_u32(q03_1)));
            vst1q_u64(out +  6, vmovl_high_u32(q03_1));
            vst1q_u64(out +  8, vmovl_u32(vget_low_u32(q03_2)));
            vst1q_u64(out + 10, vmovl_high_u32(q03_2));
            vst1q_u64(out + 12, vmovl_u32(vget_low_u32(q03_3)));
            vst1q_u64(out + 14, vmovl_high_u32(q03_3));
            return;
        }
        uint16x8_t u45_0 = vreinterpretq_u16_u8(vzip1q_u8(b[4], b[5]));
        uint16x8_t u45_1 = vreinterpretq_u16_u8(vzip2q_u8(b[4], b[5]));
        uint16x8_t u67_0 = vreinterpretq_u16_u8(vzip1q_u8(b[6], b[7]));
        uint16x8_t u67_1 = vreinterpretq_u16_u8(vzip2q_u8(b[6], b[7]));
        uint32x4_t q47_0 = vreinterpretq_u32_u16(vzip1q_u16(u45_0, u67_0));
        uint32x4_t q47_1 = vreinterpretq_u32_u16(vzip2q_u16(u45_0, u67_0));
        uint32x4_t q47_2 = vreinterpretq_u32_u16(vzip1q_u16(u45_1, u67_1));
        uint32x4_t q47_3 = vreinterpretq_u32_u16(vzip2q_u16(u45_1, u67_1));
        vst1q_u64(out +  0, vreinterpretq_u64_u32(vzip1q_u32(q03_0, q47_0)));
        vst1q_u64(out +  2, vreinterpretq_u64_u32(vzip2q_u32(q03_0, q47_0)));
        vst1q_u64(out +  4, vreinterpretq_u64_u32(vzip1q_u32(q03_1, q47_1)));
        vst1q_u64(out +  6, vreinterpretq_u64_u32(vzip2q_u32(q03_1, q47_1)));
        vst1q_u64(out +  8, vreinterpretq_u64_u32(vzip1q_u32(q03_2, q47_2)));
        vst1q_u64(out + 10, vreinterpretq_u64_u32(vzip2q_u32(q03_2, q47_2)));
        vst1q_u64(out + 12, vreinterpretq_u64_u32(vzip1q_u32(q03_3, q47_3)));
        vst1q_u64(out + 14, vreinterpretq_u64_u32(vzip2q_u32(q03_3, q47_3)));
    }
    #elif HAPLA_SSE2
    static inline __m128i hapla_pack_rows_sse2(
        const uint8_t *__restrict G, Py_ssize_t H, Py_ssize_t j0, Py_ssize_t nr,
        Py_ssize_t h0, Py_ssize_t t, __m128i *vbad
    ) {
        __m128i a0 = _mm_loadu_si128((const __m128i *)(G + (j0 + 0) * H + h0 + t));
        if (nr == 1) { *vbad = _mm_or_si128(*vbad, a0); return a0; }
        __m128i a1 = _mm_loadu_si128((const __m128i *)(G + (j0 + 1) * H + h0 + t));
        __m128i any = _mm_or_si128(a0, a1);
        __m128i p01 = _mm_or_si128(a0, _mm_add_epi8(a1, a1));
        if (nr == 2) { *vbad = _mm_or_si128(*vbad, any); return p01; }
        __m128i a2 = _mm_loadu_si128((const __m128i *)(G + (j0 + 2) * H + h0 + t));
        any = _mm_or_si128(any, a2);
        __m128i p23 = a2;
        if (nr >= 4) {
            __m128i a3 = _mm_loadu_si128((const __m128i *)(G + (j0 + 3) * H + h0 + t));
            any = _mm_or_si128(any, a3);
            p23 = _mm_or_si128(a2, _mm_add_epi8(a3, a3));
        }
        __m128i p03 = _mm_or_si128(p01, _mm_slli_epi16(p23, 2));
        if (nr <= 4) { *vbad = _mm_or_si128(*vbad, any); return p03; }
        __m128i a4 = _mm_loadu_si128((const __m128i *)(G + (j0 + 4) * H + h0 + t));
        any = _mm_or_si128(any, a4);
        __m128i p45 = a4;
        if (nr >= 6) {
            __m128i a5 = _mm_loadu_si128((const __m128i *)(G + (j0 + 5) * H + h0 + t));
            any = _mm_or_si128(any, a5);
            p45 = _mm_or_si128(a4, _mm_add_epi8(a5, a5));
        }
        __m128i p47 = p45;
        if (nr >= 7) {
            __m128i a6 = _mm_loadu_si128((const __m128i *)(G + (j0 + 6) * H + h0 + t));
            any = _mm_or_si128(any, a6);
            __m128i p67 = a6;
            if (nr == 8) {
                __m128i a7 = _mm_loadu_si128((const __m128i *)(G + (j0 + 7) * H + h0 + t));
                any = _mm_or_si128(any, a7);
                p67 = _mm_or_si128(a6, _mm_add_epi8(a7, a7));
            }
            p47 = _mm_or_si128(p45, _mm_slli_epi16(p67, 2));
        }
        *vbad = _mm_or_si128(*vbad, any);
        return _mm_or_si128(p03, _mm_slli_epi16(p47, 4));
    }

    static inline void hapla_transpose16_sse2(const __m128i b[8], uint64_t *__restrict out) {
        __m128i u01_0 = _mm_unpacklo_epi8(b[0], b[1]), u01_1 = _mm_unpackhi_epi8(b[0], b[1]);
        __m128i u23_0 = _mm_unpacklo_epi8(b[2], b[3]), u23_1 = _mm_unpackhi_epi8(b[2], b[3]);
        __m128i u45_0 = _mm_unpacklo_epi8(b[4], b[5]), u45_1 = _mm_unpackhi_epi8(b[4], b[5]);
        __m128i u67_0 = _mm_unpacklo_epi8(b[6], b[7]), u67_1 = _mm_unpackhi_epi8(b[6], b[7]);
        __m128i q03_0 = _mm_unpacklo_epi16(u01_0, u23_0), q03_1 = _mm_unpackhi_epi16(u01_0, u23_0);
        __m128i q03_2 = _mm_unpacklo_epi16(u01_1, u23_1), q03_3 = _mm_unpackhi_epi16(u01_1, u23_1);
        __m128i q47_0 = _mm_unpacklo_epi16(u45_0, u67_0), q47_1 = _mm_unpackhi_epi16(u45_0, u67_0);
        __m128i q47_2 = _mm_unpacklo_epi16(u45_1, u67_1), q47_3 = _mm_unpackhi_epi16(u45_1, u67_1);
        _mm_storeu_si128((__m128i *)(out +  0), _mm_unpacklo_epi32(q03_0, q47_0));
        _mm_storeu_si128((__m128i *)(out +  2), _mm_unpackhi_epi32(q03_0, q47_0));
        _mm_storeu_si128((__m128i *)(out +  4), _mm_unpacklo_epi32(q03_1, q47_1));
        _mm_storeu_si128((__m128i *)(out +  6), _mm_unpackhi_epi32(q03_1, q47_1));
        _mm_storeu_si128((__m128i *)(out +  8), _mm_unpacklo_epi32(q03_2, q47_2));
        _mm_storeu_si128((__m128i *)(out + 10), _mm_unpackhi_epi32(q03_2, q47_2));
        _mm_storeu_si128((__m128i *)(out + 12), _mm_unpacklo_epi32(q03_3, q47_3));
        _mm_storeu_si128((__m128i *)(out + 14), _mm_unpackhi_epi32(q03_3, q47_3));
    }
    #endif

    static inline int hapla_pack_b8_u8(
        const uint8_t *__restrict G, Py_ssize_t H, Py_ssize_t bits, uint8_t *__restrict out
    ) {
        #if HAPLA_AVX512
        if (hapla_has_avx512() && H >= 64) return hapla_pack_b8_u8_avx512(G, H, bits, out);
        #endif
        #if HAPLA_AVX2
        if (hapla_has_avx2() && H >= 32) return hapla_pack_b8_u8_avx2(G, H, bits, out);
        #endif
        uint8_t bad = 0;
        Py_ssize_t h = 0;
        #if HAPLA_NEON
        uint8x16_t vbad = vdupq_n_u8(0);
        for (; h + 16 <= H; h += 16) {
            vst1q_u8(out + h, hapla_pack_rows_neon(G, H, 0, bits, 0, h, &vbad));
        }
        if (vmaxvq_u8(vandq_u8(vbad, vdupq_n_u8(0xFEu))) != 0) bad = 1;
        #elif HAPLA_SSE2
        __m128i vbad = _mm_setzero_si128();
        for (; h + 16 <= H; h += 16) {
            _mm_storeu_si128((__m128i *)(out + h), hapla_pack_rows_sse2(G, H, 0, bits, 0, h, &vbad));
        }
        if (_mm_movemask_epi8(_mm_cmpeq_epi8(_mm_and_si128(vbad, _mm_set1_epi8((char)0xFEu)), _mm_setzero_si128())) != 0xFFFF) bad = 1;
        #endif
        for (; h < H; h++) {
            uint8_t v = 0, any = 0;
            for (Py_ssize_t b = 0; b < bits; b++) {
                uint8_t x = G[b * H + h];
                any |= x;
                v |= (uint8_t)((x & 1u) << b);
            }
            bad |= (uint8_t)((any & 0xFEu) != 0);
            out[h] = v;
        }
        return bad != 0;
    }

    static inline int hapla_pack_b16_u16(
        const uint8_t *__restrict G, Py_ssize_t H, Py_ssize_t bits, uint16_t *__restrict out
    ) {
        #if HAPLA_AVX512
        if (hapla_has_avx512() && H >= 64) return hapla_pack_b16_u16_avx512(G, H, bits, out);
        #endif
        #if HAPLA_AVX2
        if (hapla_has_avx2() && H >= 32) return hapla_pack_b16_u16_avx2(G, H, bits, out);
        #endif
        uint8_t bad = 0;
        Py_ssize_t hi_nr = bits - 8;
        Py_ssize_t h = 0;
        #if HAPLA_NEON
        uint8x16_t vbad = vdupq_n_u8(0);
        for (; h + 16 <= H; h += 16) {
            uint8x16_t lo = hapla_pack_rows_neon(G, H, 0, 8, 0, h, &vbad);
            uint8x16_t hi = hapla_pack_rows_neon(G, H, 8, hi_nr, 0, h, &vbad);
            vst1q_u16(out + h + 0, vreinterpretq_u16_u8(vzip1q_u8(lo, hi)));
            vst1q_u16(out + h + 8, vreinterpretq_u16_u8(vzip2q_u8(lo, hi)));
        }
        if (vmaxvq_u8(vandq_u8(vbad, vdupq_n_u8(0xFEu))) != 0) bad = 1;
        #elif HAPLA_SSE2
        __m128i vbad = _mm_setzero_si128();
        for (; h + 16 <= H; h += 16) {
            __m128i lo = hapla_pack_rows_sse2(G, H, 0, 8, 0, h, &vbad);
            __m128i hi = hapla_pack_rows_sse2(G, H, 8, hi_nr, 0, h, &vbad);
            _mm_storeu_si128((__m128i *)(out + h + 0), _mm_unpacklo_epi8(lo, hi));
            _mm_storeu_si128((__m128i *)(out + h + 8), _mm_unpackhi_epi8(lo, hi));
        }
        if (_mm_movemask_epi8(_mm_cmpeq_epi8(_mm_and_si128(vbad, _mm_set1_epi8((char)0xFEu)), _mm_setzero_si128())) != 0xFFFF) bad = 1;
        #endif
        for (; h < H; h++) {
            uint16_t v = 0;
            uint8_t any = 0;
            for (Py_ssize_t b = 0; b < bits; b++) {
                uint8_t x = G[b * H + h];
                any |= x;
                v |= (uint16_t)(x & 1u) << b;
            }
            bad |= (uint8_t)((any & 0xFEu) != 0);
            out[h] = v;
        }
        return bad != 0;
    }

    static inline int hapla_pack_word_complete(
        const uint8_t *__restrict G, Py_ssize_t H, Py_ssize_t j_beg, Py_ssize_t bits,
        Py_ssize_t h0, Py_ssize_t T, uint64_t *__restrict out
    ) {
        #if HAPLA_AVX512
        if (hapla_has_avx512() && T >= 64) {
            return hapla_pack_word_complete_avx512(G, H, j_beg, bits, h0, T, out);
        }
        #endif
        #if HAPLA_AVX2
        if (hapla_has_avx2() && T >= 32) {
            return hapla_pack_word_complete_avx2(G, H, j_beg, bits, h0, T, out);
        }
        #endif
        uint8_t bad = 0;
        Py_ssize_t nb = (bits + 7) >> 3;
        Py_ssize_t t = 0;
        #if HAPLA_NEON
        uint8x16_t vbad = vdupq_n_u8(0);
        const uint8x16_t zero = vdupq_n_u8(0);
        for (; t + 16 <= T; t += 16) {
            uint8x16_t b[8];
            for (Py_ssize_t g = 0; g < nb; g++) {
                Py_ssize_t nr = bits - (g << 3);
                if (nr > 8) nr = 8;
                b[g] = hapla_pack_rows_neon(G, H, j_beg + (g << 3), nr, h0, t, &vbad);
            }
            for (Py_ssize_t g = nb; g < 8; g++) b[g] = zero;
            hapla_transpose16_neon(b, nb, out + t);
        }
        if (vmaxvq_u8(vandq_u8(vbad, vdupq_n_u8(0xFEu))) != 0) bad = 1;
        #elif HAPLA_SSE2
        __m128i vbad = _mm_setzero_si128();
        const __m128i zero = _mm_setzero_si128();
        for (; t + 16 <= T; t += 16) {
            __m128i b[8];
            for (Py_ssize_t g = 0; g < nb; g++) {
                Py_ssize_t nr = bits - (g << 3);
                if (nr > 8) nr = 8;
                b[g] = hapla_pack_rows_sse2(G, H, j_beg + (g << 3), nr, h0, t, &vbad);
            }
            for (Py_ssize_t g = nb; g < 8; g++) b[g] = zero;
            hapla_transpose16_sse2(b, out + t);
        }
        if (_mm_movemask_epi8(_mm_cmpeq_epi8(_mm_and_si128(vbad, _mm_set1_epi8((char)0xFEu)), zero)) != 0xFFFF) bad = 1;
        #endif
        for (; t < T; t++) {
            uint64_t w = 0;
            uint8_t any = 0;
            for (Py_ssize_t j = 0; j < bits; j++) {
                uint8_t v = G[(j_beg + j) * H + h0 + t];
                any |= v;
                w |= (uint64_t)(v & 1u) << j;
            }
            bad |= (uint8_t)(any & 0xFEu);
            out[t] = w;
        }
        return bad != 0;
    }

    static inline int hapla_pack_word_missing(
        const uint8_t *__restrict G, Py_ssize_t H, Py_ssize_t j_beg, Py_ssize_t bits,
        Py_ssize_t h0, Py_ssize_t T, uint64_t *__restrict out,
        uint64_t *__restrict mask_out, uint8_t *__restrict miss_flag
    ) {
        #if HAPLA_AVX512
        if (hapla_has_avx512() && T >= 64) {
            return hapla_pack_word_missing_avx512(G, H, j_beg, bits, h0, T, out, mask_out, miss_flag);
        }
        #endif
        #if HAPLA_AVX2
        if (hapla_has_avx2() && T >= 32) {
            return hapla_pack_word_missing_avx2(G, H, j_beg, bits, h0, T, out, mask_out, miss_flag);
        }
        #endif
        int bad = 0;
        Py_ssize_t nb = (bits + 7) >> 3;
        Py_ssize_t t = 0;
        #if HAPLA_NEON
        const uint8x16_t zero = vdupq_n_u8(0);
        const uint8x16_t vfe = vdupq_n_u8(0xFEu);
        const uint8x16_t vff = vdupq_n_u8(0xFFu);
        const uint8x16_t v1 = vdupq_n_u8(1);
        uint8x16_t vbad_all = zero;
        for (; t + 16 <= T; t += 16) {
            uint8x16_t b[8], mb[8];
            uint8x16_t vmiss_all = zero;
            int any_m = 0;
            for (Py_ssize_t g = 0; g < nb; g++) {
                Py_ssize_t nr = bits - (g << 3);
                if (nr > 8) nr = 8;
                uint8x16_t vany = zero;
                uint8x16_t pg = hapla_pack_rows_neon(G, H, j_beg + (g << 3), nr, h0, t, &vany);
                if (__builtin_expect(vmaxvq_u8(vandq_u8(vany, vfe)) == 0, 1)) {
                    b[g] = pg;
                    mb[g] = zero;
                } else {
                    any_m = 1;
                    uint8x16_t x_acc = zero, m_acc = zero;
                    for (Py_ssize_t r = 0; r < nr; r++) {
                        uint8x16_t vr = vld1q_u8(G + (j_beg + (g << 3) + r) * H + h0 + t);
                        uint8x16_t is_ff = vceqq_u8(vr, vff);
                        vbad_all = vorrq_u8(vbad_all, vbicq_u8(vandq_u8(vr, vfe), is_ff));
                        uint8x16_t c = vbicq_u8(vr, is_ff);
                        uint8x16_t m = vandq_u8(is_ff, v1);
                        vmiss_all = vorrq_u8(vmiss_all, m);
                        int8x16_t sh = vdupq_n_s8((int8_t)r);
                        x_acc = vorrq_u8(x_acc, vshlq_u8(c, sh));
                        m_acc = vorrq_u8(m_acc, vshlq_u8(m, sh));
                    }
                    b[g] = x_acc;
                    mb[g] = m_acc;
                }
            }
            for (Py_ssize_t g = nb; g < 8; g++) { b[g] = zero; mb[g] = zero; }
            hapla_transpose16_neon(b, nb, out + t);
            if (mask_out != NULL) {
                if (any_m) hapla_transpose16_neon(mb, nb, mask_out + t);
                else memset(mask_out + t, 0, 16 * sizeof(uint64_t));
            }
            if (any_m && miss_flag != NULL) {
                vst1q_u8(miss_flag + t, vorrq_u8(vld1q_u8(miss_flag + t), vmiss_all));
            }
        }
        if (vmaxvq_u8(vbad_all) != 0) bad = 1;
        #elif HAPLA_SSE2
        const __m128i zero = _mm_setzero_si128();
        const __m128i vfe = _mm_set1_epi8((char)0xFEu);
        const __m128i vff = _mm_set1_epi8((char)0xFFu);
        const __m128i v1 = _mm_set1_epi8(1);
        __m128i vbad_all = zero;
        for (; t + 16 <= T; t += 16) {
            __m128i b[8], mb[8];
            __m128i vmiss_all = zero;
            int any_m = 0;
            for (Py_ssize_t g = 0; g < nb; g++) {
                Py_ssize_t nr = bits - (g << 3);
                if (nr > 8) nr = 8;
                __m128i vany = zero;
                __m128i pg = hapla_pack_rows_sse2(G, H, j_beg + (g << 3), nr, h0, t, &vany);
                if (__builtin_expect(
                    _mm_movemask_epi8(_mm_cmpeq_epi8(_mm_and_si128(vany, vfe), zero)) == 0xFFFF, 1
                )) {
                    b[g] = pg;
                    mb[g] = zero;
                } else {
                    any_m = 1;
                    __m128i x_acc = zero, m_acc = zero;
                    for (Py_ssize_t r = 0; r < nr; r++) {
                        __m128i vr = _mm_loadu_si128((const __m128i *)(G + (j_beg + (g << 3) + r) * H + h0 + t));
                        __m128i is_ff = _mm_cmpeq_epi8(vr, vff);
                        vbad_all = _mm_or_si128(vbad_all, _mm_andnot_si128(is_ff, _mm_and_si128(vr, vfe)));
                        __m128i c = _mm_andnot_si128(is_ff, vr);
                        __m128i m = _mm_and_si128(is_ff, v1);
                        vmiss_all = _mm_or_si128(vmiss_all, m);
                        if (r == 0) { x_acc = c; m_acc = m; }
                        else {
                            x_acc = _mm_or_si128(x_acc, _mm_slli_epi16(c, (int)r));
                            m_acc = _mm_or_si128(m_acc, _mm_slli_epi16(m, (int)r));
                        }
                    }
                    b[g] = x_acc;
                    mb[g] = m_acc;
                }
            }
            for (Py_ssize_t g = nb; g < 8; g++) { b[g] = zero; mb[g] = zero; }
            hapla_transpose16_sse2(b, out + t);
            if (mask_out != NULL) {
                if (any_m) hapla_transpose16_sse2(mb, mask_out + t);
                else memset(mask_out + t, 0, 16 * sizeof(uint64_t));
            }
            if (any_m && miss_flag != NULL) {
                __m128i prev = _mm_loadu_si128((const __m128i *)(miss_flag + t));
                _mm_storeu_si128((__m128i *)(miss_flag + t), _mm_or_si128(prev, vmiss_all));
            }
        }
        if (_mm_movemask_epi8(_mm_cmpeq_epi8(vbad_all, zero)) != 0xFFFF) bad = 1;
        #endif
        for (; t < T; t++) {
            uint64_t xw = 0, mw = 0;
            for (Py_ssize_t j = 0; j < bits; j++) {
                uint8_t v = G[(j_beg + j) * H + h0 + t];
                if (v <= 1u) xw |= (uint64_t)v << j;
                else if (v == 255u) {
                    mw |= 1ULL << j;
                    if (miss_flag != NULL) miss_flag[t] = 1;
                } else bad = 1;
            }
            out[t] = xw;
            if (mask_out != NULL) mask_out[t] = mw;
        }
        return bad;
    }

    #if HAPLA_AVX2
    HAPLA_TARGET_AVX2
    static void hapla_lik_accum_avx2(
        double *__restrict acc, const uint8_t *__restrict r_row,
        Py_ssize_t K, double o_j, double z_j
    ) {
        __m256d vo = _mm256_set1_pd(o_j), vz = _mm256_set1_pd(z_j);
        __m256i v0 = _mm256_setzero_si256();
        Py_ssize_t a = 0;
        for (; a + 4 <= K; a += 4) {
            int r4;
            memcpy(&r4, r_row + a, 4);
            __m256i m = _mm256_cmpgt_epi64(_mm256_cvtepu8_epi64(_mm_cvtsi32_si128(r4)), v0);
            __m256d add = _mm256_blendv_pd(vz, vo, _mm256_castsi256_pd(m));
            _mm256_storeu_pd(acc + a, _mm256_add_pd(_mm256_loadu_pd(acc + a), add));
        }
        for (; a < K; a++) acc[a] += r_row[a] ? o_j : z_j;
    }
    #endif

    static inline void hapla_lik_accum(
        double *__restrict acc, const uint8_t *__restrict r_row,
        Py_ssize_t K, double o_j, double z_j
    ) {
        #if HAPLA_AVX2
        if (K >= 8 && hapla_has_avx2()) {
            hapla_lik_accum_avx2(acc, r_row, K, o_j, z_j);
            return;
        }
        #endif
        Py_ssize_t a = 0;
        #if HAPLA_NEON
        float64x2_t vo = vdupq_n_f64(o_j), vz = vdupq_n_f64(z_j);
        for (; a + 2 <= K; a += 2) {
            uint64_t m0 = r_row[a] ? ~0ULL : 0ULL;
            uint64_t m1 = r_row[a + 1] ? ~0ULL : 0ULL;
            uint64x2_t mask = { m0, m1 };
            float64x2_t add = vbslq_f64(mask, vo, vz);
            vst1q_f64(acc + a, vaddq_f64(vld1q_f64(acc + a), add));
        }
        #endif
        for (; a < K; a++) acc[a] += r_row[a] ? o_j : z_j;
    }

    static inline void hapla_lik_mono_init(
        double *__restrict acc, const uint64_t *__restrict R_bits,
        const uint64_t *__restrict maj_bits, const uint64_t *__restrict mono_mask,
        Py_ssize_t K, Py_ssize_t Q, Py_ssize_t n_mono, double log_min, double log_max
    ) {
        double base = (double)n_mono * log_max;
        double diff = log_min - log_max;
        if (Q == 1) {
            uint64_t mb = maj_bits[0], mm = mono_mask[0];
            for (Py_ssize_t a = 0; a < K; a++) {
                uint32_t mism = hapla_popcount((R_bits[a] ^ mb) & mm);
                acc[a] = base + (double)mism * diff;
            }
        } else {
            for (Py_ssize_t a = 0; a < K; a++) {
                const uint64_t *__restrict ra = R_bits + a * Q;
                uint32_t mism = 0;
                for (Py_ssize_t q = 0; q < Q; q++) {
                    mism += hapla_popcount((ra[q] ^ maj_bits[q]) & mono_mask[q]);
                }
                acc[a] = base + (double)mism * diff;
            }
        }
    }

    static inline int hapla_pack_medians(
        const uint8_t *__restrict medians, Py_ssize_t K, Py_ssize_t B,
        Py_ssize_t Q, uint64_t *__restrict R
    ) {
        if (K <= 0) return 0;
        uint8_t bad = 0;
        memset(R, 0, (size_t)K * (size_t)Q * sizeof(uint64_t));
        for (Py_ssize_t k = 0; k < K; k++) {
            const uint8_t *__restrict row = medians + k * B;
            uint64_t *__restrict dst = R + k * Q;
            for (Py_ssize_t q = 0; q < Q; q++) {
                Py_ssize_t j_beg = q << 6;
                Py_ssize_t bits = B - j_beg > 64 ? 64 : B - j_beg;
                uint64_t word = 0;
                Py_ssize_t j = 0;
                for (; j + 8 <= bits; j += 8) {
                    const uint8_t *p = row + j_beg + j;
                    bad |= (uint8_t)((p[0] | p[1] | p[2] | p[3] | p[4] | p[5] | p[6] | p[7]) & 0xFEu);
                    uint64_t bv = (uint64_t)(
                        (p[0] & 1u) | ((p[1] & 1u) << 1) | ((p[2] & 1u) << 2) | ((p[3] & 1u) << 3) |
                        ((p[4] & 1u) << 4) | ((p[5] & 1u) << 5) | ((p[6] & 1u) << 6) | ((p[7] & 1u) << 7)
                    );
                    word |= bv << j;
                }
                for (; j < bits; j++) {
                    uint8_t v = row[j_beg + j];
                    bad |= (uint8_t)(v & 0xFEu);
                    word |= (uint64_t)(v & 1u) << j;
                }
                dst[q] = word;
            }
        }
        return bad != 0;
    }

    typedef struct {
        uint64_t key;
        uint32_t gv;
        uint32_t pad;
    } hapla_slot64_t;

    typedef struct {
        uint32_t gv;
        uint32_t idx;
    } hapla_slot32_t;

    #if HAPLA_AVX512_POPCNT
    HAPLA_TARGET_AVX512_POPCNT
    static void hapla_best4_avx512(
        const uint64_t *__restrict X, const uint32_t *__restrict m_idx, Py_ssize_t n_m,
        const uint64_t *__restrict R, int K, Py_ssize_t Q, uint32_t B, uint8_t *__restrict out_dst
    ) {
        uint64_t init = ((uint64_t)(B + 1) << 8) | 255u;
        const __m512i zero = _mm512_setzero_si512();
        const Py_ssize_t Q8 = Q & ~(Py_ssize_t)7;
        const __mmask8 tm = (Q > Q8) ? (__mmask8)((1u << (unsigned)(Q - Q8)) - 1u) : 0;
        Py_ssize_t t = 0;
        for (; t + 4 <= n_m; t += 4) {
            const uint64_t *__restrict p0 = X + (Py_ssize_t)m_idx[t + 0] * Q;
            const uint64_t *__restrict p1 = X + (Py_ssize_t)m_idx[t + 1] * Q;
            const uint64_t *__restrict p2 = X + (Py_ssize_t)m_idx[t + 2] * Q;
            const uint64_t *__restrict p3 = X + (Py_ssize_t)m_idx[t + 3] * Q;
            uint64_t b0 = init, b1 = init, b2 = init, b3 = init;
            for (int k = 0; k < K; k++) {
                const uint64_t *__restrict rk = R + (Py_ssize_t)k * Q;
                uint64_t ik = (uint64_t)(255u - (uint32_t)k);
                __m512i s0 = zero, s1 = zero, s2 = zero, s3 = zero;
                for (Py_ssize_t q = 0; q < Q8; q += 8) {
                    __m512i vr = _mm512_loadu_si512((const void *)(rk + q));
                    s0 = _mm512_add_epi64(s0, _mm512_popcnt_epi64(_mm512_xor_si512(_mm512_loadu_si512((const void *)(p0 + q)), vr)));
                    s1 = _mm512_add_epi64(s1, _mm512_popcnt_epi64(_mm512_xor_si512(_mm512_loadu_si512((const void *)(p1 + q)), vr)));
                    s2 = _mm512_add_epi64(s2, _mm512_popcnt_epi64(_mm512_xor_si512(_mm512_loadu_si512((const void *)(p2 + q)), vr)));
                    s3 = _mm512_add_epi64(s3, _mm512_popcnt_epi64(_mm512_xor_si512(_mm512_loadu_si512((const void *)(p3 + q)), vr)));
                }
                if (tm) {
                    __m512i vr = _mm512_maskz_loadu_epi64(tm, rk + Q8);
                    s0 = _mm512_add_epi64(s0, _mm512_popcnt_epi64(_mm512_xor_si512(_mm512_maskz_loadu_epi64(tm, p0 + Q8), vr)));
                    s1 = _mm512_add_epi64(s1, _mm512_popcnt_epi64(_mm512_xor_si512(_mm512_maskz_loadu_epi64(tm, p1 + Q8), vr)));
                    s2 = _mm512_add_epi64(s2, _mm512_popcnt_epi64(_mm512_xor_si512(_mm512_maskz_loadu_epi64(tm, p2 + Q8), vr)));
                    s3 = _mm512_add_epi64(s3, _mm512_popcnt_epi64(_mm512_xor_si512(_mm512_maskz_loadu_epi64(tm, p3 + Q8), vr)));
                }
                uint64_t c0 = ((uint64_t)hapla_hsum_u64_avx512(s0) << 8) | ik;
                uint64_t c1 = ((uint64_t)hapla_hsum_u64_avx512(s1) << 8) | ik;
                uint64_t c2 = ((uint64_t)hapla_hsum_u64_avx512(s2) << 8) | ik;
                uint64_t c3 = ((uint64_t)hapla_hsum_u64_avx512(s3) << 8) | ik;
                if (c0 < b0) b0 = c0;
                if (c1 < b1) b1 = c1;
                if (c2 < b2) b2 = c2;
                if (c3 < b3) b3 = c3;
            }
            out_dst[t + 0] = (uint8_t)(255u - (b0 & 255u));
            out_dst[t + 1] = (uint8_t)(255u - (b1 & 255u));
            out_dst[t + 2] = (uint8_t)(255u - (b2 & 255u));
            out_dst[t + 3] = (uint8_t)(255u - (b3 & 255u));
        }
        for (; t < n_m; t++) {
            const uint64_t *__restrict p0 = X + (Py_ssize_t)m_idx[t] * Q;
            uint64_t b0 = init;
            for (int k = 0; k < K; k++) {
                uint32_t d0 = hapla_dist_words_avx512(p0, R + (Py_ssize_t)k * Q, Q);
                uint64_t c0 = ((uint64_t)d0 << 8) | (uint64_t)(255u - (uint32_t)k);
                if (c0 < b0) b0 = c0;
            }
            out_dst[t] = (uint8_t)(255u - (b0 & 255u));
        }
    }
    #endif

    #if HAPLA_AVX2 && HAPLA_POPCNT
    #if !(HAPLA_AVX2_NATIVE && HAPLA_POPCNT_NATIVE)
    __attribute__((target("avx2,popcnt"), noinline))
    #endif
    static void hapla_best4_avx2(
        const uint64_t *__restrict X, const uint32_t *__restrict m_idx, Py_ssize_t n_m,
        const uint64_t *__restrict R, int K, Py_ssize_t Q, uint32_t B, uint8_t *__restrict out_dst
    ) {
        uint64_t init = ((uint64_t)(B + 1) << 8) | 255u;
        const __m256i lut = _mm256_setr_epi8(
            0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
            0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4
        );
        const __m256i low_mask = _mm256_set1_epi8(0x0F);
        const __m256i zero = _mm256_setzero_si256();
        Py_ssize_t t = 0;
        for (; t + 4 <= n_m; t += 4) {
            const uint64_t *__restrict p0 = X + (Py_ssize_t)m_idx[t + 0] * Q;
            const uint64_t *__restrict p1 = X + (Py_ssize_t)m_idx[t + 1] * Q;
            const uint64_t *__restrict p2 = X + (Py_ssize_t)m_idx[t + 2] * Q;
            const uint64_t *__restrict p3 = X + (Py_ssize_t)m_idx[t + 3] * Q;
            uint64_t b0 = init, b1 = init, b2 = init, b3 = init;
            for (int k = 0; k < K; k++) {
                const uint64_t *__restrict rk = R + (Py_ssize_t)k * Q;
                uint64_t ik = (uint64_t)(255u - (uint32_t)k);
                __m256i s0 = zero, s1 = zero, s2 = zero, s3 = zero;
                Py_ssize_t q = 0;
                while (q + 4 <= Q) {
                    Py_ssize_t q_end = q + 112 < Q ? q + 112 : Q;
                    __m256i a0 = zero, a1 = zero, a2 = zero, a3 = zero;
                    for (; q + 4 <= q_end; q += 4) {
                        __m256i vr = _mm256_loadu_si256((const __m256i *)(rk + q));
                        __m256i x0 = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)(p0 + q)), vr);
                        __m256i x1 = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)(p1 + q)), vr);
                        __m256i x2 = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)(p2 + q)), vr);
                        __m256i x3 = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)(p3 + q)), vr);
                        a0 = _mm256_add_epi8(a0, _mm256_add_epi8(
                            _mm256_shuffle_epi8(lut, _mm256_and_si256(x0, low_mask)),
                            _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(x0, 4), low_mask))
                        ));
                        a1 = _mm256_add_epi8(a1, _mm256_add_epi8(
                            _mm256_shuffle_epi8(lut, _mm256_and_si256(x1, low_mask)),
                            _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(x1, 4), low_mask))
                        ));
                        a2 = _mm256_add_epi8(a2, _mm256_add_epi8(
                            _mm256_shuffle_epi8(lut, _mm256_and_si256(x2, low_mask)),
                            _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(x2, 4), low_mask))
                        ));
                        a3 = _mm256_add_epi8(a3, _mm256_add_epi8(
                            _mm256_shuffle_epi8(lut, _mm256_and_si256(x3, low_mask)),
                            _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(x3, 4), low_mask))
                        ));
                    }
                    s0 = _mm256_add_epi64(s0, _mm256_sad_epu8(a0, zero));
                    s1 = _mm256_add_epi64(s1, _mm256_sad_epu8(a1, zero));
                    s2 = _mm256_add_epi64(s2, _mm256_sad_epu8(a2, zero));
                    s3 = _mm256_add_epi64(s3, _mm256_sad_epu8(a3, zero));
                }
                __m128i t0 = _mm_add_epi64(_mm256_castsi256_si128(s0), _mm256_extracti128_si256(s0, 1));
                __m128i t1 = _mm_add_epi64(_mm256_castsi256_si128(s1), _mm256_extracti128_si256(s1, 1));
                __m128i t2 = _mm_add_epi64(_mm256_castsi256_si128(s2), _mm256_extracti128_si256(s2, 1));
                __m128i t3 = _mm_add_epi64(_mm256_castsi256_si128(s3), _mm256_extracti128_si256(s3, 1));
                uint32_t d0 = (uint32_t)_mm_cvtsi128_si32(_mm_add_epi64(t0, _mm_unpackhi_epi64(t0, t0)));
                uint32_t d1 = (uint32_t)_mm_cvtsi128_si32(_mm_add_epi64(t1, _mm_unpackhi_epi64(t1, t1)));
                uint32_t d2 = (uint32_t)_mm_cvtsi128_si32(_mm_add_epi64(t2, _mm_unpackhi_epi64(t2, t2)));
                uint32_t d3 = (uint32_t)_mm_cvtsi128_si32(_mm_add_epi64(t3, _mm_unpackhi_epi64(t3, t3)));
                for (; q < Q; q++) {
                    uint64_t rv = rk[q];
                    d0 += (unsigned)__builtin_popcountll(p0[q] ^ rv);
                    d1 += (unsigned)__builtin_popcountll(p1[q] ^ rv);
                    d2 += (unsigned)__builtin_popcountll(p2[q] ^ rv);
                    d3 += (unsigned)__builtin_popcountll(p3[q] ^ rv);
                }
                uint64_t c0 = ((uint64_t)d0 << 8) | ik, c1 = ((uint64_t)d1 << 8) | ik;
                uint64_t c2 = ((uint64_t)d2 << 8) | ik, c3 = ((uint64_t)d3 << 8) | ik;
                if (c0 < b0) b0 = c0;
                if (c1 < b1) b1 = c1;
                if (c2 < b2) b2 = c2;
                if (c3 < b3) b3 = c3;
            }
            out_dst[t + 0] = (uint8_t)(255u - (b0 & 255u));
            out_dst[t + 1] = (uint8_t)(255u - (b1 & 255u));
            out_dst[t + 2] = (uint8_t)(255u - (b2 & 255u));
            out_dst[t + 3] = (uint8_t)(255u - (b3 & 255u));
        }
        for (; t < n_m; t++) {
            const uint64_t *__restrict p0 = X + (Py_ssize_t)m_idx[t] * Q;
            uint64_t b0 = init;
            for (int k = 0; k < K; k++) {
                const uint64_t *__restrict rk = R + (Py_ssize_t)k * Q;
                uint32_t d0 = 0;
                for (Py_ssize_t q = 0; q < Q; q++) d0 += (unsigned)__builtin_popcountll(p0[q] ^ rk[q]);
                uint64_t c0 = ((uint64_t)d0 << 8) | (uint64_t)(255u - (uint32_t)k);
                if (c0 < b0) b0 = c0;
            }
            out_dst[t] = (uint8_t)(255u - (b0 & 255u));
        }
    }
    #endif

    #if HAPLA_POPCNT
    HAPLA_TARGET_POPCNT
    static void hapla_best4_popcnt(
        const uint64_t *__restrict X, const uint32_t *__restrict m_idx, Py_ssize_t n_m,
        const uint64_t *__restrict R, int K, Py_ssize_t Q, uint32_t B, uint8_t *__restrict out_dst
    ) {
        uint64_t init = ((uint64_t)(B + 1) << 8) | 255u;
        Py_ssize_t t = 0;
        if (Q == 2) {
            for (; t + 4 <= n_m; t += 4) {
                const uint64_t *p0 = X + (Py_ssize_t)m_idx[t + 0] * 2;
                const uint64_t *p1 = X + (Py_ssize_t)m_idx[t + 1] * 2;
                const uint64_t *p2 = X + (Py_ssize_t)m_idx[t + 2] * 2;
                const uint64_t *p3 = X + (Py_ssize_t)m_idx[t + 3] * 2;
                uint64_t x00 = p0[0], x01 = p0[1], x10 = p1[0], x11 = p1[1];
                uint64_t x20 = p2[0], x21 = p2[1], x30 = p3[0], x31 = p3[1];
                uint64_t b0 = init, b1 = init, b2 = init, b3 = init;
                for (int k = 0; k < K; k++) {
                    uint64_t r0 = R[2 * k], r1 = R[2 * k + 1];
                    uint64_t ik = (uint64_t)(255u - (uint32_t)k);
                    uint64_t c0 = ((uint64_t)(__builtin_popcountll(x00 ^ r0) + __builtin_popcountll(x01 ^ r1)) << 8) | ik;
                    uint64_t c1 = ((uint64_t)(__builtin_popcountll(x10 ^ r0) + __builtin_popcountll(x11 ^ r1)) << 8) | ik;
                    uint64_t c2 = ((uint64_t)(__builtin_popcountll(x20 ^ r0) + __builtin_popcountll(x21 ^ r1)) << 8) | ik;
                    uint64_t c3 = ((uint64_t)(__builtin_popcountll(x30 ^ r0) + __builtin_popcountll(x31 ^ r1)) << 8) | ik;
                    if (c0 < b0) b0 = c0;
                    if (c1 < b1) b1 = c1;
                    if (c2 < b2) b2 = c2;
                    if (c3 < b3) b3 = c3;
                }
                out_dst[t + 0] = (uint8_t)(255u - (b0 & 255u));
                out_dst[t + 1] = (uint8_t)(255u - (b1 & 255u));
                out_dst[t + 2] = (uint8_t)(255u - (b2 & 255u));
                out_dst[t + 3] = (uint8_t)(255u - (b3 & 255u));
            }
        } else if (Q == 3) {
            for (; t + 4 <= n_m; t += 4) {
                const uint64_t *p0 = X + (Py_ssize_t)m_idx[t + 0] * 3;
                const uint64_t *p1 = X + (Py_ssize_t)m_idx[t + 1] * 3;
                const uint64_t *p2 = X + (Py_ssize_t)m_idx[t + 2] * 3;
                const uint64_t *p3 = X + (Py_ssize_t)m_idx[t + 3] * 3;
                uint64_t b0 = init, b1 = init, b2 = init, b3 = init;
                for (int k = 0; k < K; k++) {
                    const uint64_t *rk = R + (Py_ssize_t)k * 3;
                    uint64_t r0 = rk[0], r1 = rk[1], r2 = rk[2];
                    uint64_t ik = (uint64_t)(255u - (uint32_t)k);
                    uint64_t c0 = ((uint64_t)(__builtin_popcountll(p0[0] ^ r0) + __builtin_popcountll(p0[1] ^ r1) + __builtin_popcountll(p0[2] ^ r2)) << 8) | ik;
                    uint64_t c1 = ((uint64_t)(__builtin_popcountll(p1[0] ^ r0) + __builtin_popcountll(p1[1] ^ r1) + __builtin_popcountll(p1[2] ^ r2)) << 8) | ik;
                    uint64_t c2 = ((uint64_t)(__builtin_popcountll(p2[0] ^ r0) + __builtin_popcountll(p2[1] ^ r1) + __builtin_popcountll(p2[2] ^ r2)) << 8) | ik;
                    uint64_t c3 = ((uint64_t)(__builtin_popcountll(p3[0] ^ r0) + __builtin_popcountll(p3[1] ^ r1) + __builtin_popcountll(p3[2] ^ r2)) << 8) | ik;
                    if (c0 < b0) b0 = c0;
                    if (c1 < b1) b1 = c1;
                    if (c2 < b2) b2 = c2;
                    if (c3 < b3) b3 = c3;
                }
                out_dst[t + 0] = (uint8_t)(255u - (b0 & 255u));
                out_dst[t + 1] = (uint8_t)(255u - (b1 & 255u));
                out_dst[t + 2] = (uint8_t)(255u - (b2 & 255u));
                out_dst[t + 3] = (uint8_t)(255u - (b3 & 255u));
            }
        }
        for (; t < n_m; t++) {
            const uint64_t *p0 = X + (Py_ssize_t)m_idx[t] * Q;
            uint64_t b0 = init;
            for (int k = 0; k < K; k++) {
                const uint64_t *rk = R + (Py_ssize_t)k * Q;
                uint32_t d0 = 0;
                for (Py_ssize_t q = 0; q < Q; q++) d0 += (unsigned)__builtin_popcountll(p0[q] ^ rk[q]);
                uint64_t c0 = ((uint64_t)d0 << 8) | (uint64_t)(255u - (uint32_t)k);
                if (c0 < b0) b0 = c0;
            }
            out_dst[t] = (uint8_t)(255u - (b0 & 255u));
        }
    }
    #endif

    static Py_ssize_t hapla_predict_direct_b8_u8(
        const uint8_t *__restrict X8, const uint64_t *__restrict R,
        const uint8_t *__restrict act_idx, int K, Py_ssize_t H, uint32_t B,
        uint16_t *__restrict dir_gv, uint8_t cur_gen, uint8_t *__restrict labels
    ) {
        uint32_t best_d;
        uint16_t gen_hi = (uint16_t)cur_gen << 8;
        for (int k = 0; k < K; k++) {
            dir_gv[R[k]] = gen_hi | (uint16_t)k;
        }
        for (Py_ssize_t h = 0; h < H; h++) {
            uint8_t key = X8[h];
            uint16_t gv = dir_gv[key];
            if (__builtin_expect((uint8_t)(gv >> 8) == cur_gen, 1)) {
                labels[h] = (uint8_t)(gv & 0xFFu);
            } else {
                uint64_t word = (uint64_t)key;
                uint8_t dst = hapla_best_center(&word, 0, R, NULL, act_idx, K, 1, B, &best_d);
                dir_gv[key] = gen_hi | (uint16_t)dst;
                labels[h] = dst;
            }
        }
        return 0;
    }

    static Py_ssize_t hapla_predict_direct_b16_u16(
        const uint16_t *__restrict X16, const uint64_t *__restrict R,
        const uint8_t *__restrict act_idx, int K, Py_ssize_t H, uint32_t B,
        uint16_t *__restrict dir_gv, uint8_t cur_gen, uint8_t *__restrict labels
    ) {
        uint32_t best_d;
        uint16_t gen_hi = (uint16_t)cur_gen << 8;
        for (int k = 0; k < K; k++) {
            dir_gv[R[k]] = gen_hi | (uint16_t)k;
        }
        for (Py_ssize_t h = 0; h < H; h++) {
            uint16_t key = X16[h];
            uint16_t gv = dir_gv[key];
            if (__builtin_expect((uint8_t)(gv >> 8) == cur_gen, 1)) {
                labels[h] = (uint8_t)(gv & 0xFFu);
            } else {
                uint64_t word = (uint64_t)key;
                uint8_t dst = hapla_best_center(&word, 0, R, NULL, act_idx, K, 1, B, &best_d);
                dir_gv[key] = gen_hi | (uint16_t)dst;
                labels[h] = dst;
            }
        }
        return 0;
    }

    static Py_ssize_t hapla_predict_direct_b16(
        const uint64_t *__restrict X, const uint8_t *__restrict miss,
        const uint64_t *__restrict R, const uint8_t *__restrict act_idx,
        int K, Py_ssize_t H, uint32_t B, uint16_t *__restrict dir_gv,
        uint8_t cur_gen, uint8_t *__restrict labels
    ) {
        uint32_t best_d;
        Py_ssize_t n_miss = 0;
        uint16_t gen_hi = (uint16_t)cur_gen << 8;
        for (int k = 0; k < K; k++) {
            dir_gv[R[k]] = gen_hi | (uint16_t)k;
        }
        for (Py_ssize_t h = 0; h < H; h++) {
            if (miss != NULL && miss[h]) { labels[h] = 255; n_miss++; continue; }
            uint64_t key = X[h];
            uint16_t gv = dir_gv[key];
            if (__builtin_expect((uint8_t)(gv >> 8) == cur_gen, 1)) {
                labels[h] = (uint8_t)(gv & 0xFFu);
            } else {
                uint8_t dst = hapla_best_center(&key, 0, R, NULL, act_idx, K, 1, B, &best_d);
                dir_gv[key] = gen_hi | (uint16_t)dst;
                labels[h] = dst;
            }
        }
        return n_miss;
    }

    static Py_ssize_t hapla_predict_hashed_q1(
        const uint64_t *__restrict X, const uint8_t *__restrict miss,
        const uint64_t *__restrict R, const uint8_t *__restrict act_idx,
        int K, Py_ssize_t H, uint32_t B,
        hapla_slot64_t *__restrict ht, uint32_t ht_mask, int ht_shift,
        uint32_t *__restrict miss_h, uint32_t *__restrict dup_h,
        uint32_t *__restrict dup_u, uint8_t *__restrict miss_dst,
        uint32_t *__restrict tmp_d, uint32_t cur_gen, uint8_t *__restrict labels
    ) {
        Py_ssize_t used = 0, n_miss = 0, n_miss_u = 0, n_dup = 0;
        Py_ssize_t cap_lim = (Py_ssize_t)(ht_mask + 1u) >> 1;
        uint32_t gen_hi = cur_gen << 8;
        for (int k = 0; k < K; k++) {
            uint64_t word = R[k];
            uint32_t key = (uint32_t)(((word ^ (word >> 32)) * 11400714819323198485ULL) >> ht_shift);
            for (int probe = 0; probe < 32; probe++) {
                uint32_t gv = ht[key].gv;
                if ((gv >> 8) != cur_gen) {
                    ht[key].gv = gen_hi | (uint32_t)k;
                    ht[key].key = word;
                    ht[key].pad = 0x80000000u | (uint32_t)k;
                    used++;
                    break;
                }
                if (ht[key].key == word) {
                    ht[key].gv = gen_hi | (uint32_t)k;
                    ht[key].pad = 0x80000000u | (uint32_t)k;
                    break;
                }
                key = (key + 1u) & ht_mask;
            }
        }
        for (Py_ssize_t h = 0; h < H; h++) {
            if (miss != NULL && miss[h]) { labels[h] = 255; n_miss++; continue; }
            uint64_t word = X[h];
            uint32_t key = (uint32_t)(((word ^ (word >> 32)) * 11400714819323198485ULL) >> ht_shift);
            uint32_t gv0 = ht[key].gv;
            if (__builtin_expect((gv0 >> 8) == cur_gen && ht[key].key == word, 1)) {
                uint32_t idx = ht[key].pad;
                if (idx & 0x80000000u) {
                    labels[h] = (uint8_t)(gv0 & 0xFFu);
                } else {
                    dup_h[n_dup] = (uint32_t)h;
                    dup_u[n_dup++] = idx;
                }
                continue;
            }
            int probe = 0, found = 0;
            while (probe < 32) {
                uint32_t gv = ht[key].gv;
                if ((gv >> 8) != cur_gen) break;
                if (ht[key].key == word) {
                    uint32_t idx = ht[key].pad;
                    if (idx & 0x80000000u) {
                        labels[h] = (uint8_t)(gv & 0xFFu);
                    } else {
                        dup_h[n_dup] = (uint32_t)h;
                        dup_u[n_dup++] = idx;
                    }
                    found = 1;
                    break;
                }
                key = (key + 1u) & ht_mask;
                probe++;
            }
            if (!found) {
                uint32_t u = (uint32_t)n_miss_u++;
                miss_h[u] = (uint32_t)h;
                if (probe < 32 && (ht[key].gv >> 8) != cur_gen && used < cap_lim) {
                    ht[key].gv = gen_hi;
                    ht[key].key = word;
                    ht[key].pad = u;
                    used++;
                }
            }
        }
        if (n_miss_u > 0) {
            hapla_best_batch(X, miss_h, n_miss_u, R, act_idx, K, B, tmp_d, miss_dst);
            for (Py_ssize_t u = 0; u < n_miss_u; u++) labels[miss_h[u]] = miss_dst[u];
            for (Py_ssize_t d = 0; d < n_dup; d++) labels[dup_h[d]] = miss_dst[dup_u[d]];
        }
        return n_miss;
    }

    static Py_ssize_t hapla_predict_hashed_multi(
        const uint64_t *__restrict X, const uint8_t *__restrict miss,
        const uint64_t *__restrict R, const uint32_t *__restrict pop_R,
        const uint8_t *__restrict act_idx, int K, Py_ssize_t H, Py_ssize_t Q, uint32_t B,
        hapla_slot32_t *__restrict ht, uint32_t ht_mask, int ht_shift, uint32_t *__restrict miss_h,
        uint32_t *__restrict dup_h, uint32_t *__restrict dup_u, uint8_t *__restrict miss_dst,
        uint32_t cur_gen, uint8_t *__restrict labels
    ) {
        Py_ssize_t used = 0, n_miss = 0, n_miss_u = 0, n_dup = 0;
        Py_ssize_t cap_lim = (Py_ssize_t)((ht_mask + 1u) >> 1);
        uint32_t best_d, gen_hi = cur_gen << 8;
        size_t row_bytes = (size_t)Q * sizeof(uint64_t);
        for (int k = 0; k < K; k++) {
            const uint64_t *rk = R + (Py_ssize_t)k * Q;
            uint64_t hv = rk[0];
            for (Py_ssize_t q = 1; q < Q; q++) hv = (hv ^ rk[q]) * 11400714819323198485ULL;
            uint32_t key = (uint32_t)(((hv ^ (hv >> 32)) * 11400714819323198485ULL) >> ht_shift);
            for (int probe = 0; probe < 32; probe++) {
                uint32_t gv = ht[key].gv;
                if ((gv >> 8) != cur_gen) {
                    ht[key].gv = gen_hi | (uint32_t)k;
                    ht[key].idx = 0x80000000u | (uint32_t)k;
                    used++;
                    break;
                }
                const uint64_t *rp = R + (Py_ssize_t)(ht[key].idx & 0xFFu) * Q;
                int eq = (Q == 2) ? (rp[0] == rk[0] && rp[1] == rk[1])
                                  : (memcmp(rp, rk, row_bytes) == 0);
                if (eq) {
                    ht[key].gv = gen_hi | (uint32_t)k;
                    ht[key].idx = 0x80000000u | (uint32_t)k;
                    break;
                }
                key = (key + 1u) & ht_mask;
            }
        }
        for (Py_ssize_t h = 0; h < H; h++) {
            if (miss != NULL && miss[h]) { labels[h] = 255; n_miss++; continue; }
            const uint64_t *xh = X + h * Q;
            uint64_t hv = xh[0];
            for (Py_ssize_t q = 1; q < Q; q++) hv = (hv ^ xh[q]) * 11400714819323198485ULL;
            uint32_t key = (uint32_t)(((hv ^ (hv >> 32)) * 11400714819323198485ULL) >> ht_shift);
            int probe = 0, found = 0;
            while (probe < 32) {
                uint32_t gv = ht[key].gv;
                if ((gv >> 8) != cur_gen) break;
                uint32_t idx = ht[key].idx;
                const uint64_t *xp = (idx & 0x80000000u)
                    ? (R + (Py_ssize_t)(idx & 0xFFu) * Q)
                    : (X + (Py_ssize_t)miss_h[idx] * Q);
                int eq = (Q == 2) ? (xp[0] == xh[0] && xp[1] == xh[1])
                                  : (memcmp(xp, xh, row_bytes) == 0);
                if (eq) {
                    if (idx & 0x80000000u) {
                        labels[h] = (uint8_t)(gv & 0xFFu);
                    } else {
                        dup_h[n_dup] = (uint32_t)h;
                        dup_u[n_dup++] = idx;
                    }
                    found = 1;
                    break;
                }
                key = (key + 1u) & ht_mask;
                probe++;
            }
            if (!found) {
                uint32_t u = (uint32_t)n_miss_u++;
                miss_h[u] = (uint32_t)h;
                if (probe < 32 && (ht[key].gv >> 8) != cur_gen && used < cap_lim) {
                    ht[key].gv = gen_hi;
                    ht[key].idx = u;
                    used++;
                }
            }
        }
        if (n_miss_u > 0) {
            #if HAPLA_AVX512_POPCNT
            if (Q >= 4 && hapla_has_avx512_popcnt()) {
                hapla_best4_avx512(X, miss_h, n_miss_u, R, K, Q, B, miss_dst);
            } else
            #endif
            #if HAPLA_AVX2 && HAPLA_POPCNT
            if (Q >= 4 && hapla_has_avx2() && hapla_has_popcnt()) {
                hapla_best4_avx2(X, miss_h, n_miss_u, R, K, Q, B, miss_dst);
            } else
            #endif
            #if HAPLA_POPCNT
            if ((Q == 2 || Q == 3) && hapla_has_popcnt()) {
                hapla_best4_popcnt(X, miss_h, n_miss_u, R, K, Q, B, miss_dst);
            } else
            #endif
            #if HAPLA_NEON
            if (Q >= 2) {
                hapla_best4_neon(X, miss_h, n_miss_u, R, K, Q, B, miss_dst);
            } else
            #endif
            {
                for (Py_ssize_t u = 0; u < n_miss_u; u++) {
                    const uint64_t *xh = X + (Py_ssize_t)miss_h[u] * Q;
                    uint32_t px = 0;
                    if (Q > 16) hapla_pop_rows(xh, &px, 1, Q);
                    miss_dst[u] = hapla_best_center(xh, px, R, pop_R, act_idx, K, Q, B, &best_d);
                }
            }
            for (Py_ssize_t u = 0; u < n_miss_u; u++) labels[miss_h[u]] = miss_dst[u];
            for (Py_ssize_t d = 0; d < n_dup; d++) labels[dup_h[d]] = miss_dst[dup_u[d]];
        }
        return n_miss;
    }

    #if HAPLA_AVX512_POPCNT
    HAPLA_TARGET_AVX512_POPCNT
    static void hapla_predict_scan_k23_q1_avx512(
        const uint64_t *__restrict X, const uint64_t *__restrict R, int K,
        Py_ssize_t H, uint8_t *__restrict labels
    ) {
        __m512i vr0 = _mm512_set1_epi64((long long)R[0]);
        __m512i vr1 = _mm512_set1_epi64((long long)R[1]);
        Py_ssize_t h = 0;
        if (K == 2) {
            for (; h + 8 <= H; h += 8) {
                __m512i vx = _mm512_loadu_si512((const void *)(X + h));
                __m512i d0 = _mm512_popcnt_epi64(_mm512_xor_si512(vx, vr0));
                __m512i d1 = _mm512_popcnt_epi64(_mm512_xor_si512(vx, vr1));
                __mmask8 m1 = _mm512_cmple_epu64_mask(d1, d0);
                uint64_t mask = (uint64_t)m1;
                for (int t = 0; t < 8; t++) labels[h + t] = (uint8_t)((mask >> t) & 1u);
            }
            for (; h < H; h++) {
                uint32_t d0 = (unsigned)__builtin_popcountll(X[h] ^ R[0]);
                uint32_t d1 = (unsigned)__builtin_popcountll(X[h] ^ R[1]);
                labels[h] = d1 <= d0 ? 1 : 0;
            }
        } else {
            __m512i vr2 = _mm512_set1_epi64((long long)R[2]);
            for (; h + 8 <= H; h += 8) {
                __m512i vx = _mm512_loadu_si512((const void *)(X + h));
                __m512i d0 = _mm512_popcnt_epi64(_mm512_xor_si512(vx, vr0));
                __m512i d1 = _mm512_popcnt_epi64(_mm512_xor_si512(vx, vr1));
                __m512i d2 = _mm512_popcnt_epi64(_mm512_xor_si512(vx, vr2));
                __m512i m01 = _mm512_min_epu64(d0, d1);
                __mmask8 w1 = _mm512_cmple_epu64_mask(d1, d0);
                __mmask8 w2 = _mm512_cmple_epu64_mask(d2, m01);
                unsigned b1 = (unsigned)w1, b2 = (unsigned)w2;
                for (int t = 0; t < 8; t++) {
                    labels[h + t] = ((b2 >> t) & 1u) ? 2 : (uint8_t)((b1 >> t) & 1u);
                }
            }
            for (; h < H; h++) {
                uint32_t d0 = (unsigned)__builtin_popcountll(X[h] ^ R[0]);
                uint32_t d1 = (unsigned)__builtin_popcountll(X[h] ^ R[1]);
                uint32_t d2 = (unsigned)__builtin_popcountll(X[h] ^ R[2]);
                uint32_t bd = d1 <= d0 ? d1 : d0;
                uint8_t dst = d1 <= d0 ? 1 : 0;
                labels[h] = d2 <= bd ? 2 : dst;
            }
        }
    }
    #endif

    #if HAPLA_POPCNT
    HAPLA_TARGET_POPCNT
    static void hapla_predict_scan_k23_q1_popcnt(
        const uint64_t *__restrict X, const uint64_t *__restrict R, int K,
        Py_ssize_t H, uint8_t *__restrict labels
    ) {
        uint64_t r0 = R[0], r1 = R[1];
        if (K == 2) {
            for (Py_ssize_t h = 0; h < H; h++) {
                uint64_t x = X[h];
                labels[h] = (uint8_t)(__builtin_popcountll(x ^ r1) <= __builtin_popcountll(x ^ r0));
            }
        } else {
            uint64_t r2 = R[2];
            for (Py_ssize_t h = 0; h < H; h++) {
                uint64_t x = X[h];
                int d0 = __builtin_popcountll(x ^ r0);
                int d1 = __builtin_popcountll(x ^ r1);
                int d2 = __builtin_popcountll(x ^ r2);
                int bd = d1 <= d0 ? d1 : d0;
                uint8_t dst = d1 <= d0 ? 1 : 0;
                labels[h] = d2 <= bd ? 2 : dst;
            }
        }
    }
    #endif

    static Py_ssize_t hapla_predict_scan(
        const uint64_t *__restrict X, const uint8_t *__restrict miss,
        const uint64_t *__restrict R, const uint32_t *__restrict pop_R,
        const uint8_t *__restrict act_idx, int K, Py_ssize_t H, Py_ssize_t Q,
        uint32_t B, uint8_t *__restrict labels
    ) {
        uint32_t best_d;
        Py_ssize_t n_miss = 0;
        if (Q == 1 && (K == 2 || K == 3)) {
            if (miss == NULL) {
                #if HAPLA_AVX512_POPCNT
                if (hapla_has_avx512_popcnt() && H >= 8) {
                    hapla_predict_scan_k23_q1_avx512(X, R, K, H, labels);
                    return 0;
                }
                #endif
                #if HAPLA_POPCNT
                if (hapla_has_popcnt()) {
                    hapla_predict_scan_k23_q1_popcnt(X, R, K, H, labels);
                    return 0;
                }
                #endif
                #if HAPLA_NEON
                Py_ssize_t h = 0;
                if (K == 2) {
                    for (; h + 4 <= H; h += 4) {
                        uint32x4_t d0 = hapla_pop4_q1_neon(R[0], X + h);
                        uint32x4_t d1 = hapla_pop4_q1_neon(R[1], X + h);
                        uint32_t w[4];
                        vst1q_u32(w, vandq_u32(vcleq_u32(d1, d0), vdupq_n_u32(1)));
                        labels[h + 0] = (uint8_t)w[0];
                        labels[h + 1] = (uint8_t)w[1];
                        labels[h + 2] = (uint8_t)w[2];
                        labels[h + 3] = (uint8_t)w[3];
                    }
                    for (; h < H; h++) {
                        labels[h] = (uint8_t)(
                            __builtin_popcountll(X[h] ^ R[1]) <= __builtin_popcountll(X[h] ^ R[0])
                        );
                    }
                    return 0;
                } else {
                    for (; h + 4 <= H; h += 4) {
                        uint32x4_t d0 = hapla_pop4_q1_neon(R[0], X + h);
                        uint32x4_t d1 = hapla_pop4_q1_neon(R[1], X + h);
                        uint32x4_t d2 = hapla_pop4_q1_neon(R[2], X + h);
                        uint32x4_t m01 = vminq_u32(d0, d1);
                        uint32x4_t w01 = vandq_u32(vcleq_u32(d1, d0), vdupq_n_u32(1));
                        uint32x4_t dst = vbslq_u32(vcleq_u32(d2, m01), vdupq_n_u32(2), w01);
                        uint32_t w[4];
                        vst1q_u32(w, dst);
                        labels[h + 0] = (uint8_t)w[0];
                        labels[h + 1] = (uint8_t)w[1];
                        labels[h + 2] = (uint8_t)w[2];
                        labels[h + 3] = (uint8_t)w[3];
                    }
                    for (; h < H; h++) {
                        int d0 = __builtin_popcountll(X[h] ^ R[0]);
                        int d1 = __builtin_popcountll(X[h] ^ R[1]);
                        int d2 = __builtin_popcountll(X[h] ^ R[2]);
                        int bd = d1 <= d0 ? d1 : d0;
                        uint8_t dst = d1 <= d0 ? 1 : 0;
                        labels[h] = d2 <= bd ? 2 : dst;
                    }
                    return 0;
                }
                #endif
            } else {
                uint64_t r0 = R[0], r1 = R[1], r2 = K == 3 ? R[2] : 0;
                for (Py_ssize_t h = 0; h < H; h++) {
                    if (miss[h]) { labels[h] = 255; n_miss++; continue; }
                    uint64_t x = X[h];
                    uint32_t d0 = hapla_popcount(x ^ r0);
                    uint32_t d1 = hapla_popcount(x ^ r1);
                    uint32_t bd = d1 <= d0 ? d1 : d0;
                    uint8_t dst = d1 <= d0 ? 1 : 0;
                    if (K == 3 && hapla_popcount(x ^ r2) <= bd) dst = 2;
                    labels[h] = dst;
                }
                return n_miss;
            }
        }
        if (Q >= 2 && miss == NULL && H >= 4) {
            static const uint32_t idx_blk[64] = {
                 0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15,
                16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31,
                32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47,
                48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63,
            };
            for (Py_ssize_t h0 = 0; h0 < H; h0 += 64) {
                Py_ssize_t len = (h0 + 64 <= H) ? 64 : (H - h0);
                const uint64_t *X0 = X + h0 * Q;
                #if HAPLA_AVX512_POPCNT
                if (Q >= 4 && hapla_has_avx512_popcnt()) {
                    hapla_best4_avx512(X0, idx_blk, len, R, K, Q, B, labels + h0);
                    continue;
                }
                #endif
                #if HAPLA_AVX2 && HAPLA_POPCNT
                if (Q >= 4 && hapla_has_avx2() && hapla_has_popcnt()) {
                    hapla_best4_avx2(X0, idx_blk, len, R, K, Q, B, labels + h0);
                    continue;
                }
                #endif
                #if HAPLA_POPCNT
                if ((Q == 2 || Q == 3) && hapla_has_popcnt()) {
                    hapla_best4_popcnt(X0, idx_blk, len, R, K, Q, B, labels + h0);
                    continue;
                }
                #endif
                #if HAPLA_NEON
                hapla_best4_neon(X0, idx_blk, len, R, K, Q, B, labels + h0);
                #else
                (void)idx_blk;
                for (Py_ssize_t t = 0; t < len; t++) {
                    const uint64_t *xh = X0 + t * Q;
                    uint32_t px = 0;
                    if (Q > 16) hapla_pop_rows(xh, &px, 1, Q);
                    labels[h0 + t] = hapla_best_center(xh, px, R, pop_R, act_idx, K, Q, B, &best_d);
                }
                #endif
            }
            return 0;
        }
        for (Py_ssize_t h = 0; h < H; h++) {
            if (miss != NULL && miss[h]) { labels[h] = 255; n_miss++; continue; }
            const uint64_t *xh = X + h * Q;
            uint32_t px = 0;
            if (Q > 16) hapla_pop_rows(xh, &px, 1, Q);
            labels[h] = hapla_best_center(xh, px, R, pop_R, act_idx, K, Q, B, &best_d);
        }
        return n_miss;
    }

    static const char HAPLA_PKD_DIG2[201] =
        "0001020304050607080910111213141516171819"
        "2021222324252627282930313233343536373839"
        "4041424344454647484950515253545556575859"
        "6061626364656667686970717273747576777879"
        "8081828384858687888990919293949596979899";

    static inline char *hapla_put_u64(char *dst, uint64_t v) {
        char tmp[24];
        char *p = tmp + sizeof(tmp);
        while (v >= 100ULL) {
            uint64_t q = v / 100ULL;
            unsigned r = (unsigned)(v - q * 100ULL);
            p -= 2;
            memcpy(p, HAPLA_PKD_DIG2 + 2 * r, 2);
            v = q;
        }
        if (v >= 10ULL) {
            p -= 2;
            memcpy(p, HAPLA_PKD_DIG2 + 2 * (unsigned)v, 2);
        } else {
            *--p = (char)('0' + (unsigned)v);
        }
        size_t n = (size_t)((tmp + sizeof(tmp)) - p);
        memcpy(dst, p, n);
        return dst + n;
    }

    static inline size_t hapla_fmt_bim_win(
        char *dst, const char *chrom, size_t clen, int64_t w, int64_t B, int64_t beg, int K
    ) {
        char pre[128], suf[64];
        char *pp = pre;
        memcpy(pp, chrom, clen); pp += clen;
        *pp++ = '\t';
        memcpy(pp, chrom, clen); pp += clen;
        *pp++ = '_'; *pp++ = 'W';
        pp = hapla_put_u64(pp, (uint64_t)w);
        *pp++ = '_'; *pp++ = 'K';
        size_t plen = (size_t)(pp - pre);

        char *sp = suf;
        *sp++ = '_'; *sp++ = 'B';
        sp = hapla_put_u64(sp, (uint64_t)B);
        memcpy(sp, "\t0\t", 3); sp += 3;
        sp = hapla_put_u64(sp, (uint64_t)beg);
        memcpy(sp, "\tK\t0\n", 5); sp += 5;
        size_t slen = (size_t)(sp - suf);

        char *out = dst;
        for (int k = 1; k <= K; k++) {
            memcpy(out, pre, plen); out += plen;
            if (k < 10) {
                *out++ = (char)('0' + k);
            } else if (k < 100) {
                memcpy(out, HAPLA_PKD_DIG2 + 2 * k, 2); out += 2;
            } else {
                out = hapla_put_u64(out, (uint64_t)k);
            }
            memcpy(out, suf, slen); out += slen;
        }
        return (size_t)(out - dst);
    }
    """
    ctypedef struct hapla_slot64_t:
        u64 key
        u32 gv
        u32 pad
    ctypedef struct hapla_slot32_t:
        u32 gv
        u32 idx
    unsigned hapla_popcount(unsigned long long) noexcept nogil
    unsigned hapla_ctz(unsigned long long) noexcept nogil
    void hapla_pop_rows(const u64*, u32*, Py_ssize_t, Py_ssize_t) noexcept nogil
    u8 hapla_best_center(
        const u64*, u32, const u64*, const u32*, const u8*, int, Py_ssize_t, u32, u32*
    ) noexcept nogil
    void hapla_best_batch(
        const u64*, const u32*, Py_ssize_t, const u64*, const u8*, int, u32, u32*, u8*
    ) noexcept nogil
    Py_ssize_t hapla_scan_chg(
        const u64*, const u32*, u32*, const u8*, const u64*, const u32*, const u8*,
        int, int, u32*, u8*, Py_ssize_t, Py_ssize_t
    ) noexcept nogil
    void hapla_update_dcc(
        const u64*, const u64*, const u64*, const u8*, int, const u8*, int, const u8*, int,
        u32*, Py_ssize_t
    ) noexcept nogil
    Py_ssize_t hapla_shifted_pass1(
        const u64*, const u64*, u32*, const u32*, u32, int64_t, Py_ssize_t, u32*, u32*, u32*
    ) noexcept nogil
    void hapla_best_tri(
        const u64*, const u32*, const u32*, Py_ssize_t, const u64*, const u32*, const u64*,
        const u8*, int, int, Py_ssize_t, u32, u32*, u8*
    ) noexcept nogil
    Py_ssize_t hapla_scan_chg_tri(
        const u64*, u32*, const u32*, const u32*, const u32*, const u64*, const u8*,
        int, const u8*, int, u32*, u32*, u8*, Py_ssize_t
    ) noexcept nogil
    u64 hapla_median_word(const u32*, Py_ssize_t, u32) noexcept nogil
    Py_ssize_t hapla_furthest(
        const u64*, const u32*, const u32*, Py_ssize_t, Py_ssize_t, u32
    ) noexcept nogil
    u32 hapla_max_u32(const u32*, Py_ssize_t) noexcept nogil
    int hapla_pack_word_complete(
        const u8*, Py_ssize_t, Py_ssize_t, Py_ssize_t, Py_ssize_t, Py_ssize_t, u64*
    ) noexcept nogil
    int hapla_pack_b8_u8(const u8*, Py_ssize_t, Py_ssize_t, u8*) noexcept nogil
    int hapla_pack_b16_u16(const u8*, Py_ssize_t, Py_ssize_t, uint16_t*) noexcept nogil
    int hapla_pack_word_missing(
        const u8*, Py_ssize_t, Py_ssize_t, Py_ssize_t, Py_ssize_t, Py_ssize_t,
        u64*, u64*, u8*
    ) noexcept nogil
    void hapla_lik_accum(double*, const u8*, Py_ssize_t, double, double) noexcept nogil
    void hapla_lik_mono_init(
        double*, const u64*, const u64*, const u64*, Py_ssize_t, Py_ssize_t, Py_ssize_t,
        double, double
    ) noexcept nogil
    int hapla_pack_medians(const u8*, Py_ssize_t, Py_ssize_t, Py_ssize_t, u64*) noexcept nogil
    Py_ssize_t hapla_predict_direct_b8_u8(
        const u8*, const u64*, const u8*, int, Py_ssize_t, u32, uint16_t*, u8, u8*
    ) noexcept nogil
    Py_ssize_t hapla_predict_direct_b16_u16(
        const uint16_t*, const u64*, const u8*, int, Py_ssize_t, u32, uint16_t*, u8, u8*
    ) noexcept nogil
    Py_ssize_t hapla_predict_direct_b16(
        const u64*, const u8*, const u64*, const u8*, int, Py_ssize_t, u32,
        uint16_t*, u8, u8*
    ) noexcept nogil
    Py_ssize_t hapla_predict_hashed_q1(
        const u64*, const u8*, const u64*, const u8*, int, Py_ssize_t, u32,
        hapla_slot64_t*, u32, int, u32*, u32*, u32*, u8*, u32*, u32, u8*
    ) noexcept nogil
    Py_ssize_t hapla_predict_hashed_multi(
        const u64*, const u8*, const u64*, const u32*, const u8*, int, Py_ssize_t,
        Py_ssize_t, u32, hapla_slot32_t*, u32, int, u32*, u32*, u32*, u8*, u32, u8*
    ) noexcept nogil
    Py_ssize_t hapla_predict_scan(
        const u64*, const u8*, const u64*, const u32*, const u8*, int, Py_ssize_t,
        Py_ssize_t, u32, u8*
    ) noexcept nogil
    size_t hapla_fmt_bim_win(
        char*, const char*, size_t, int64_t, int64_t, int64_t, int
    ) noexcept nogil

hapla_simd_caps()


##### Workspaces


### Grow one native buffer on demand without losing the previous pointer on OOM
cdef Py_ssize_t SSIZE_MAX_VAL = <Py_ssize_t>((<size_t>-1) >> 1)


cdef inline int _grow(void** ptr, Py_ssize_t* cap, Py_ssize_t need, size_t elem) noexcept nogil:
    cdef void* p
    if need < 0 or (elem > 0 and <size_t>need > (<size_t>-1) // elem):
        return -1
    if need <= cap[0]:
        return 0
    p = realloc(ptr[0], <size_t>need * elem)
    if p == NULL:
        return -1
    ptr[0] = p
    cap[0] = need
    return 0


### Compact adaptive candidate stored inside the per-worker nogil arena
ctypedef struct AdaptiveNode:
    double cost
    u64 lost
    Py_ssize_t beg
    Py_ssize_t end
    Py_ssize_t H_obs
    Py_ssize_t u8_off
    Py_ssize_t u32_off
    Py_ssize_t u64_off
    int K
    int mode
    bint capped
    bint exact


### Per-window output metadata recorded during fused batch clustering
ctypedef struct BatchWinInfo:
    Py_ssize_t block_i
    Py_ssize_t beg
    Py_ssize_t end
    Py_ssize_t r_off
    Py_ssize_t c_off
    Py_ssize_t n_off
    Py_ssize_t miss
    int K
    bint capped
    bint exact


### Per-input window bounds prepared before releasing the GIL
ctypedef struct BatchJobSpec:
    Py_ssize_t s0
    Py_ssize_t s1
    bint miss


### Grow-only native workspace reused across windows on one worker thread
cdef class ClusterScratch:
    cdef:
        u32* inverse
        Py_ssize_t cap_H
        u64* X
        Py_ssize_t cap_X
        u32* w
        u8* z
        u32* d
        u32* pop_X
        u32* prev_u
        u32* next_u
        u32* hit_idx
        u32* tmp_d0
        u8* hit_dst
        u8* u_to_label
        Py_ssize_t cap_U
        u32* ht_slots
        Py_ssize_t cap_ht
        u32* C
        Py_ssize_t cap_CB
        u32* sums
        Py_ssize_t cap_B
        u64* flip
        u64* R
        u64* R_old
        u64* R_act
        u64* R_chg
        Py_ssize_t cap_Q
        u32* D_cc
        u64* tile_x
        Py_ssize_t cap_tile

        # Root-block cache, parent-dedup stack, and nogil arena for adaptive partitioning
        u64* root_X
        Py_ssize_t cap_root_X
        u32* root_w
        u32* root_to_child
        Py_ssize_t cap_root_U
        u32* root_inv
        Py_ssize_t cap_root_H
        u32* miss_idx
        u32* miss_to_child
        Py_ssize_t cap_miss
        u64* miss_X
        u64* miss_M
        Py_ssize_t cap_miss_words
        u64* par_X
        Py_ssize_t cap_par_X
        Py_ssize_t par_X_n
        u32* par_w
        Py_ssize_t cap_par_w
        Py_ssize_t par_w_n
        u32* par_map
        Py_ssize_t cap_par_map
        Py_ssize_t par_map_n
        AdaptiveNode* an_nodes
        Py_ssize_t cap_an_nodes
        Py_ssize_t an_n
        u8* an_u8
        Py_ssize_t cap_an_u8
        Py_ssize_t an_u8_n
        u32* an_u32
        Py_ssize_t cap_an_u32
        Py_ssize_t an_u32_n
        u64* an_u64
        Py_ssize_t cap_an_u64
        Py_ssize_t an_u64_n

        # Reusable likelihood scratch buffers
        u64* lik_rb
        Py_ssize_t cap_lik_rb
        u8* lik_rt
        Py_ssize_t cap_lik_rt
        u32* lik_pj
        double* lik_po
        double* lik_pz
        Py_ssize_t cap_lik_B

        # Fused batch clustering staging buffers
        BatchJobSpec* bat_jobs
        Py_ssize_t cap_bat_jobs
        BatchWinInfo* bat_win
        Py_ssize_t cap_bat_win
        u8* bat_R
        Py_ssize_t cap_bat_R
        u64* bat_C
        Py_ssize_t cap_bat_C
        u64* bat_n
        Py_ssize_t cap_bat_n
        float* bat_blk
        Py_ssize_t cap_bat_blk
        u8* bat_bed
        Py_ssize_t cap_bat_bed
        u8* bat_z
        Py_ssize_t cap_bat_z

    ### Initialize workspace pointers
    def __cinit__(self):
        self.inverse = NULL
        self.X = NULL
        self.w = NULL
        self.z = NULL
        self.d = NULL
        self.pop_X = NULL
        self.prev_u = NULL
        self.next_u = NULL
        self.hit_idx = NULL
        self.tmp_d0 = NULL
        self.hit_dst = NULL
        self.u_to_label = NULL
        self.ht_slots = NULL
        self.C = NULL
        self.sums = NULL
        self.flip = NULL
        self.R = NULL
        self.R_old = NULL
        self.R_act = NULL
        self.R_chg = NULL
        self.D_cc = NULL
        self.tile_x = NULL
        self.root_X = NULL
        self.root_w = NULL
        self.root_to_child = NULL
        self.root_inv = NULL
        self.miss_idx = NULL
        self.miss_to_child = NULL
        self.miss_X = NULL
        self.miss_M = NULL
        self.par_X = NULL
        self.par_w = NULL
        self.par_map = NULL
        self.an_nodes = NULL
        self.an_u8 = NULL
        self.an_u32 = NULL
        self.an_u64 = NULL
        self.lik_rb = NULL
        self.lik_rt = NULL
        self.lik_pj = NULL
        self.lik_po = NULL
        self.lik_pz = NULL
        self.bat_jobs = NULL
        self.bat_win = NULL
        self.bat_R = NULL
        self.bat_C = NULL
        self.bat_n = NULL
        self.bat_blk = NULL
        self.bat_bed = NULL
        self.bat_z = NULL

    ### Release workspace buffers
    def __dealloc__(self):
        free(self.inverse)
        free(self.X)
        free(self.w)
        free(self.z)
        free(self.d)
        free(self.pop_X)
        free(self.prev_u)
        free(self.next_u)
        free(self.hit_idx)
        free(self.tmp_d0)
        free(self.hit_dst)
        free(self.u_to_label)
        free(self.ht_slots)
        free(self.C)
        free(self.sums)
        free(self.flip)
        free(self.R)
        free(self.R_old)
        free(self.R_act)
        free(self.R_chg)
        free(self.D_cc)
        free(self.tile_x)
        free(self.root_X)
        free(self.root_w)
        free(self.root_to_child)
        free(self.root_inv)
        free(self.miss_idx)
        free(self.miss_to_child)
        free(self.miss_X)
        free(self.miss_M)
        free(self.par_X)
        free(self.par_w)
        free(self.par_map)
        free(self.an_nodes)
        free(self.an_u8)
        free(self.an_u32)
        free(self.an_u64)
        free(self.lik_rb)
        free(self.lik_rt)
        free(self.lik_pj)
        free(self.lik_po)
        free(self.lik_pz)
        free(self.bat_jobs)
        free(self.bat_win)
        free(self.bat_R)
        free(self.bat_C)
        free(self.bat_n)
        free(self.bat_blk)
        free(self.bat_bed)
        free(self.bat_z)

    ### Ensure unique-pattern buffer capacities
    cdef int ensureUnique(self, Py_ssize_t cap_u, Py_ssize_t Q) noexcept nogil:
        cdef Py_ssize_t c
        if cap_u < 0 or Q < 0 or (Q > 0 and cap_u > SSIZE_MAX_VAL // Q):
            return -1
        if cap_u > self.cap_U:
            c = self.cap_U
            if _grow(<void**>&self.w, &c, cap_u, sizeof(u32)) < 0:
                return -1
            c = self.cap_U
            if _grow(<void**>&self.z, &c, cap_u, sizeof(u8)) < 0:
                return -1
            c = self.cap_U
            if _grow(<void**>&self.d, &c, cap_u, sizeof(u32)) < 0:
                return -1
            c = self.cap_U
            if _grow(<void**>&self.pop_X, &c, cap_u, sizeof(u32)) < 0:
                return -1
            c = self.cap_U
            if _grow(<void**>&self.prev_u, &c, cap_u, sizeof(u32)) < 0:
                return -1
            c = self.cap_U
            if _grow(<void**>&self.next_u, &c, cap_u, sizeof(u32)) < 0:
                return -1
            c = self.cap_U
            if _grow(<void**>&self.hit_idx, &c, cap_u, sizeof(u32)) < 0:
                return -1
            c = self.cap_U
            if _grow(<void**>&self.tmp_d0, &c, cap_u, sizeof(u32)) < 0:
                return -1
            c = self.cap_U
            if _grow(<void**>&self.hit_dst, &c, cap_u, sizeof(u8)) < 0:
                return -1
            c = self.cap_U
            if _grow(<void**>&self.u_to_label, &c, cap_u, sizeof(u8)) < 0:
                return -1
            self.cap_U = cap_u
        return _grow(<void**>&self.X, &self.cap_X, cap_u * Q, sizeof(u64))

    ### Ensure per-window variant, word-stride, and center-distance capacities
    cdef int ensureBQ(self, Py_ssize_t B, Py_ssize_t Q, int K_max) noexcept nogil:
        cdef Py_ssize_t c
        if (
            B < 0
            or Q < 0
            or K_max < 0
            or (B > 0 and <Py_ssize_t>K_max > SSIZE_MAX_VAL // B)
            or Q > SSIZE_MAX_VAL // 256
        ):
            return -1
        if self.D_cc == NULL:
            self.D_cc = <u32*>malloc(<size_t>(256 * 256) * sizeof(u32))
            if self.D_cc == NULL:
                return -1
        if (
            _grow(<void**>&self.C, &self.cap_CB, <Py_ssize_t>K_max * B, sizeof(u32)) < 0
            or _grow(<void**>&self.sums, &self.cap_B, B, sizeof(u32)) < 0
        ):
            return -1
        if Q > self.cap_Q:
            c = self.cap_Q
            if _grow(<void**>&self.flip, &c, Q, sizeof(u64)) < 0:
                return -1
            c = self.cap_Q * 256
            if _grow(<void**>&self.R, &c, Q * 256, sizeof(u64)) < 0:
                return -1
            c = self.cap_Q * 256
            if _grow(<void**>&self.R_old, &c, Q * 256, sizeof(u64)) < 0:
                return -1
            c = self.cap_Q * 256
            if _grow(<void**>&self.R_act, &c, Q * 256, sizeof(u64)) < 0:
                return -1
            c = self.cap_Q * 256
            if _grow(<void**>&self.R_chg, &c, Q * 256, sizeof(u64)) < 0:
                return -1
            self.cap_Q = Q
        return 0

    ### Ensure adaptive root-block cache capacities
    cdef int ensureRoot(self, Py_ssize_t H, Py_ssize_t U_root, Py_ssize_t Q) noexcept nogil:
        cdef Py_ssize_t c
        if H < 0 or U_root < 0 or Q < 0 or (Q > 0 and U_root > SSIZE_MAX_VAL // Q):
            return -1
        if _grow(<void**>&self.root_inv, &self.cap_root_H, H, sizeof(u32)) < 0:
            return -1
        if U_root > self.cap_root_U:
            c = self.cap_root_U
            if _grow(<void**>&self.root_w, &c, U_root, sizeof(u32)) < 0:
                return -1
            c = self.cap_root_U
            if _grow(<void**>&self.root_to_child, &c, U_root, sizeof(u32)) < 0:
                return -1
            self.cap_root_U = U_root
        return _grow(<void**>&self.root_X, &self.cap_root_X, U_root * Q, sizeof(u64))

    ### Ensure adaptive missing-haplotype cache capacities
    cdef int ensureMiss(self, Py_ssize_t cap_m, Py_ssize_t Q) noexcept nogil:
        cdef Py_ssize_t c
        if cap_m < 0 or Q < 0 or (Q > 0 and cap_m > SSIZE_MAX_VAL // Q):
            return -1
        if cap_m > self.cap_miss:
            c = self.cap_miss
            if _grow(<void**>&self.miss_idx, &c, cap_m, sizeof(u32)) < 0:
                return -1
            c = self.cap_miss
            if _grow(<void**>&self.miss_to_child, &c, cap_m, sizeof(u32)) < 0:
                return -1
            self.cap_miss = cap_m
        if cap_m * Q > self.cap_miss_words:
            c = self.cap_miss_words
            if _grow(<void**>&self.miss_X, &c, cap_m * Q, sizeof(u64)) < 0:
                return -1
            c = self.cap_miss_words
            if _grow(<void**>&self.miss_M, &c, cap_m * Q, sizeof(u64)) < 0:
                return -1
            self.cap_miss_words = cap_m * Q
        return 0

    ### Ensure adaptive nogil arena capacities with geometric growth
    cdef int ensureArena(
        self, Py_ssize_t add_n, Py_ssize_t add_u8, Py_ssize_t add_u32, Py_ssize_t add_u64
    ) noexcept nogil:
        cdef Py_ssize_t need, dbl
        if (
            add_n < 0 or add_u8 < 0 or add_u32 < 0 or add_u64 < 0
            or add_n > SSIZE_MAX_VAL - self.an_n
            or add_u8 > SSIZE_MAX_VAL - self.an_u8_n
            or add_u32 > SSIZE_MAX_VAL - self.an_u32_n
            or add_u64 > SSIZE_MAX_VAL - self.an_u64_n
        ):
            return -1
        need = self.an_n + add_n
        if need > self.cap_an_nodes:
            dbl = (
                SSIZE_MAX_VAL if self.cap_an_nodes > (SSIZE_MAX_VAL >> 1)
                else max(<Py_ssize_t>32, self.cap_an_nodes << 1)
            )
            if _grow(<void**>&self.an_nodes, &self.cap_an_nodes, max(need, dbl), sizeof(AdaptiveNode)) < 0:
                return -1
        need = self.an_u8_n + add_u8
        if need > self.cap_an_u8:
            dbl = (
                SSIZE_MAX_VAL if self.cap_an_u8 > (SSIZE_MAX_VAL >> 1)
                else max(<Py_ssize_t>4096, self.cap_an_u8 << 1)
            )
            if _grow(<void**>&self.an_u8, &self.cap_an_u8, max(need, dbl), sizeof(u8)) < 0:
                return -1
        need = self.an_u32_n + add_u32
        if need > self.cap_an_u32:
            dbl = (
                SSIZE_MAX_VAL if self.cap_an_u32 > (SSIZE_MAX_VAL >> 1)
                else max(<Py_ssize_t>4096, self.cap_an_u32 << 1)
            )
            if _grow(<void**>&self.an_u32, &self.cap_an_u32, max(need, dbl), sizeof(u32)) < 0:
                return -1
        need = self.an_u64_n + add_u64
        if need > self.cap_an_u64:
            dbl = (
                SSIZE_MAX_VAL if self.cap_an_u64 > (SSIZE_MAX_VAL >> 1)
                else max(<Py_ssize_t>1024, self.cap_an_u64 << 1)
            )
            if _grow(<void**>&self.an_u64, &self.cap_an_u64, max(need, dbl), sizeof(u64)) < 0:
                return -1
        return 0

    ### Ensure adaptive parent-dedup stack capacities with geometric growth
    cdef int ensurePar(
        self, Py_ssize_t add_x, Py_ssize_t add_w, Py_ssize_t add_m
    ) noexcept nogil:
        cdef Py_ssize_t need, dbl
        if (
            add_x < 0 or add_w < 0 or add_m < 0
            or add_x > SSIZE_MAX_VAL - self.par_X_n
            or add_w > SSIZE_MAX_VAL - self.par_w_n
            or add_m > SSIZE_MAX_VAL - self.par_map_n
        ):
            return -1
        need = self.par_X_n + add_x
        if need > self.cap_par_X:
            dbl = (
                SSIZE_MAX_VAL if self.cap_par_X > (SSIZE_MAX_VAL >> 1)
                else max(<Py_ssize_t>1024, self.cap_par_X << 1)
            )
            if _grow(<void**>&self.par_X, &self.cap_par_X, max(need, dbl), sizeof(u64)) < 0:
                return -1
        need = self.par_w_n + add_w
        if need > self.cap_par_w:
            dbl = (
                SSIZE_MAX_VAL if self.cap_par_w > (SSIZE_MAX_VAL >> 1)
                else max(<Py_ssize_t>1024, self.cap_par_w << 1)
            )
            if _grow(<void**>&self.par_w, &self.cap_par_w, max(need, dbl), sizeof(u32)) < 0:
                return -1
        need = self.par_map_n + add_m
        if need > self.cap_par_map:
            dbl = (
                SSIZE_MAX_VAL if self.cap_par_map > (SSIZE_MAX_VAL >> 1)
                else max(<Py_ssize_t>1024, self.cap_par_map << 1)
            )
            if _grow(<void**>&self.par_map, &self.cap_par_map, max(need, dbl), sizeof(u32)) < 0:
                return -1
        return 0

    ### Ensure likelihood scratch buffers for K clusters and B sites
    cdef int ensureLik(self, Py_ssize_t K, Py_ssize_t B, Py_ssize_t Q) noexcept nogil:
        cdef Py_ssize_t c
        if K < 0 or B < 0 or Q < 0 or (Q > 0 and K + 2 > SSIZE_MAX_VAL // Q):
            return -1
        if _grow(<void**>&self.lik_rb, &self.cap_lik_rb, (K + 2) * Q, sizeof(u64)) < 0:
            return -1
        if B > self.cap_lik_B:
            c = self.cap_lik_B
            if _grow(<void**>&self.lik_pj, &c, B, sizeof(u32)) < 0:
                return -1
            c = self.cap_lik_B
            if _grow(<void**>&self.lik_po, &c, B, sizeof(double)) < 0:
                return -1
            c = self.cap_lik_B
            if _grow(<void**>&self.lik_pz, &c, B, sizeof(double)) < 0:
                return -1
            self.cap_lik_B = B
        return 0

    ### Ensure fused batch staging capacities with geometric growth
    cdef int ensureBat(
        self,
        Py_ssize_t need_win,
        Py_ssize_t need_r,
        Py_ssize_t need_n,
        Py_ssize_t need_blk,
        Py_ssize_t need_bed,
        Py_ssize_t need_z,
    ) noexcept nogil:
        cdef Py_ssize_t dbl
        if need_win > self.cap_bat_win:
            dbl = (
                SSIZE_MAX_VAL if self.cap_bat_win > (SSIZE_MAX_VAL >> 1)
                else max(<Py_ssize_t>64, self.cap_bat_win << 1)
            )
            if _grow(<void**>&self.bat_win, &self.cap_bat_win, max(need_win, dbl), sizeof(BatchWinInfo)) < 0:
                return -1
        if need_r > self.cap_bat_R:
            dbl = (
                SSIZE_MAX_VAL if self.cap_bat_R > (SSIZE_MAX_VAL >> 1)
                else max(<Py_ssize_t>4096, self.cap_bat_R << 1)
            )
            if _grow(<void**>&self.bat_R, &self.cap_bat_R, max(need_r, dbl), sizeof(u8)) < 0:
                return -1
        if need_r > self.cap_bat_C:
            dbl = (
                SSIZE_MAX_VAL if self.cap_bat_C > (SSIZE_MAX_VAL >> 1)
                else max(<Py_ssize_t>4096, self.cap_bat_C << 1)
            )
            if _grow(<void**>&self.bat_C, &self.cap_bat_C, max(need_r, dbl), sizeof(u64)) < 0:
                return -1
        if need_n > self.cap_bat_n:
            dbl = (
                SSIZE_MAX_VAL if self.cap_bat_n > (SSIZE_MAX_VAL >> 1)
                else max(<Py_ssize_t>256, self.cap_bat_n << 1)
            )
            if _grow(<void**>&self.bat_n, &self.cap_bat_n, max(need_n, dbl), sizeof(u64)) < 0:
                return -1
        if need_blk > self.cap_bat_blk:
            dbl = (
                SSIZE_MAX_VAL if self.cap_bat_blk > (SSIZE_MAX_VAL >> 1)
                else max(<Py_ssize_t>4096, self.cap_bat_blk << 1)
            )
            if _grow(<void**>&self.bat_blk, &self.cap_bat_blk, max(need_blk, dbl), sizeof(float)) < 0:
                return -1
        if need_bed > self.cap_bat_bed:
            dbl = (
                SSIZE_MAX_VAL if self.cap_bat_bed > (SSIZE_MAX_VAL >> 1)
                else max(<Py_ssize_t>4096, self.cap_bat_bed << 1)
            )
            if _grow(<void**>&self.bat_bed, &self.cap_bat_bed, max(need_bed, dbl), sizeof(u8)) < 0:
                return -1
        if need_z > self.cap_bat_z:
            dbl = (
                SSIZE_MAX_VAL if self.cap_bat_z > (SSIZE_MAX_VAL >> 1)
                else max(<Py_ssize_t>4096, self.cap_bat_z << 1)
            )
            if _grow(<void**>&self.bat_z, &self.cap_bat_z, max(need_z, dbl), sizeof(u8)) < 0:
                return -1
        return 0


##### Hashing and Bit-Slicing Helpers


### Mix one 64-bit haplotype word into a power-of-two table slot
cdef inline Py_ssize_t hashWord(u64 x, int shift) noexcept nogil:
    return <Py_ssize_t>(((x ^ (x >> 32)) * <u64>11400714819323198485) >> shift)


### Mix a multiword haplotype into a power-of-two table slot
cdef inline Py_ssize_t hashWords(const u64* x, Py_ssize_t Q, int shift) noexcept nogil:
    cdef:
        Py_ssize_t q
        u64 h = 0
    for q in range(Q):
        h ^= x[q] + <u64>11400714819323198485 + (h << 6) + (h >> 2)
    return <Py_ssize_t>(((h ^ (h >> 32)) * <u64>11400714819323198485) >> shift)


### Compute log2(cap) shift for power-of-two hash capacity
cdef inline int hashShift(Py_ssize_t cap) noexcept nogil:
    cdef int bits = 0
    cdef Py_ssize_t v = cap
    while v > 1:
        v >>= 1
        bits += 1
    return 64 - bits


### Resolve ties by canonical reversed-SNP order
cdef inline bint precedes(const u64* a, const u64* b, Py_ssize_t Q) noexcept nogil:
    cdef Py_ssize_t q
    for q in range(Q - 1, -1, -1):
        if a[q] != b[q]:
            return a[q] < b[q]
    return False


### Sort up to 255 exact patterns in canonical reversed-SNP order
cdef void sortSmallPatterns(const u64* X, u32* order, Py_ssize_t U, Py_ssize_t Q) noexcept nogil:
    cdef:
        Py_ssize_t i, j, gap = 1
        u32 key
        u64 key_w
    for i in range(U):
        order[i] = <u32>i
    if U <= 1:
        return
    while gap < U // 3:
        gap = gap * 3 + 1
    while gap >= 1:
        if Q == 1:
            for i in range(gap, U):
                key = order[i]
                key_w = X[key]
                j = i
                while j >= gap and X[order[j - gap]] > key_w:
                    order[j] = order[j - gap]
                    j -= gap
                order[j] = key
        else:
            for i in range(gap, U):
                key = order[i]
                j = i
                while j >= gap and precedes(
                    X + <Py_ssize_t>key * Q, X + <Py_ssize_t>order[j - gap] * Q, Q
                ):
                    order[j] = order[j - gap]
                    j -= gap
                order[j] = key
        gap //= 3


### Initialize direct or open-addressing hash table for deduplication
cdef inline int initDedupTable(
    ClusterScratch sc,
    Py_ssize_t B,
    Py_ssize_t Q,
    Py_ssize_t hint,
    bint direct,
    Py_ssize_t* ht_cap_p,
    int* ht_shift_p,
) noexcept nogil:
    cdef Py_ssize_t ht_cap
    if direct:
        ht_cap = <Py_ssize_t>1 << B
        if _grow(<void**>&sc.ht_slots, &sc.cap_ht, ht_cap, sizeof(u32)) < 0:
            return -1
        if sc.ensureUnique(ht_cap, 1) < 0:
            return -1
        ht_cap_p[0] = ht_cap
        ht_shift_p[0] = 0
    else:
        ht_cap = 256
        while ht_cap < 4096 and ht_cap < hint:
            ht_cap <<= 1
        if _grow(<void**>&sc.ht_slots, &sc.cap_ht, ht_cap, sizeof(u32)) < 0:
            return -1
        if sc.ensureUnique(ht_cap >> 1, Q) < 0:
            return -1
        ht_cap_p[0] = ht_cap
        ht_shift_p[0] = hashShift(ht_cap)
    memset(sc.ht_slots, 0xFF, <size_t>ht_cap * sizeof(u32))
    return 0


### Grow open-addressing hash table and rehash existing U patterns
cdef int growHashTable(
    ClusterScratch sc,
    Py_ssize_t U,
    Py_ssize_t Q,
    Py_ssize_t* ht_cap_p,
    int* ht_shift_p,
) noexcept nogil:
    cdef:
        Py_ssize_t new_cap = ht_cap_p[0] << 1, mask = new_cap - 1, slot, u
        int new_shift = hashShift(new_cap)
        u32* slots
        u64* X
    if _grow(<void**>&sc.ht_slots, &sc.cap_ht, new_cap, sizeof(u32)) < 0:
        return -1
    if sc.ensureUnique(new_cap >> 1, Q) < 0:
        return -1
    slots = sc.ht_slots
    X = sc.X
    memset(slots, 0xFF, <size_t>new_cap * sizeof(u32))
    for u in range(U):
        slot = hashWord(X[u], new_shift) if Q == 1 else hashWords(X + u * Q, Q, new_shift)
        while slots[slot] != EMPTY:
            slot = (slot + 1) & mask
        slots[slot] = <u32>u
    ht_cap_p[0] = new_cap
    ht_shift_p[0] = new_shift
    return 0


### Insert one short pattern (B <= 10) into the direct-mapped unique table
cdef inline u32 insertDirect(
    ClusterScratch sc, u32* slots, u64 word, u32 weight, Py_ssize_t* U_p
) noexcept nogil:
    cdef u32 u = slots[word]
    if u == EMPTY:
        u = <u32>U_p[0]
        sc.X[u] = word
        sc.w[u] = weight
        slots[word] = u
        U_p[0] += 1
    else:
        sc.w[u] += weight
    return u


### Insert one single-word pattern into open-addressing hash table
cdef inline Py_ssize_t insertQ1(
    ClusterScratch sc, u64 word, u32 weight, Py_ssize_t* U_p, Py_ssize_t* ht_cap_p, int* ht_shift_p
) noexcept nogil:
    cdef:
        Py_ssize_t mask = ht_cap_p[0] - 1, slot = hashWord(word, ht_shift_p[0]), U
        u32* slots = sc.ht_slots
        u64* X = sc.X
        u32 u
    while True:
        u = slots[slot]
        if u == EMPTY:
            U = U_p[0]
            if (U << 1) >= ht_cap_p[0]:
                if growHashTable(sc, U, 1, ht_cap_p, ht_shift_p) < 0:
                    return -1
                mask = ht_cap_p[0] - 1
                slots = sc.ht_slots
                X = sc.X
                slot = hashWord(word, ht_shift_p[0])
                while slots[slot] != EMPTY:
                    slot = (slot + 1) & mask
            X[U] = word
            sc.w[U] = weight
            slots[slot] = <u32>U
            U_p[0] = U + 1
            return U
        if X[u] == word:
            sc.w[u] += weight
            return <Py_ssize_t>u
        slot = (slot + 1) & mask


### Insert one multiword pattern into open-addressing hash table
cdef inline Py_ssize_t insertMulti(
    ClusterScratch sc,
    const u64* words,
    Py_ssize_t Q,
    u32 weight,
    Py_ssize_t* U_p,
    Py_ssize_t* ht_cap_p,
    int* ht_shift_p,
) noexcept nogil:
    cdef:
        Py_ssize_t mask = ht_cap_p[0] - 1, slot = hashWords(words, Q, ht_shift_p[0]), q, U
        u32* slots = sc.ht_slots
        u64* X = sc.X
        u64* cand
        u32 u
        bint eq
    while True:
        u = slots[slot]
        if u == EMPTY:
            U = U_p[0]
            if (U << 1) >= ht_cap_p[0]:
                if growHashTable(sc, U, Q, ht_cap_p, ht_shift_p) < 0:
                    return -1
                mask = ht_cap_p[0] - 1
                slots = sc.ht_slots
                X = sc.X
                slot = hashWords(words, Q, ht_shift_p[0])
                while slots[slot] != EMPTY:
                    slot = (slot + 1) & mask
            memcpy(X + U * Q, words, <size_t>Q * sizeof(u64))
            sc.w[U] = weight
            slots[slot] = <u32>U
            U_p[0] = U + 1
            return U
        cand = X + <Py_ssize_t>u * Q
        eq = True
        for q in range(Q):
            if cand[q] != words[q]:
                eq = False
                break
        if eq:
            sc.w[u] += weight
            return <Py_ssize_t>u
        slot = (slot + 1) & mask


### Extract one single-word bit slice from a packed row
cdef inline u64 sliceOneWord(
    const u64* src_row, Py_ssize_t src_Q, Py_ssize_t start, int shift, u64 tail
) noexcept nogil:
    cdef u64 word = src_row[start] >> shift
    if shift and start + 1 < src_Q:
        word |= src_row[start + 1] << (64 - shift)
    return word & tail


### Extract a multiword bit interval [offset, offset + B) from a packed row
cdef inline void sliceWords(
    const u64* src_row,
    Py_ssize_t src_Q,
    Py_ssize_t start,
    int shift,
    u64 tail,
    Py_ssize_t Q,
    u64* dst,
) noexcept nogil:
    cdef:
        Py_ssize_t q
        u64 word
    for q in range(Q):
        word = src_row[start + q] >> shift
        if shift and start + q + 1 < src_Q:
            word |= src_row[start + q + 1] << (64 - shift)
        dst[q] = word & tail if q == Q - 1 else word


### Check whether a bit interval in a packed missing mask has any set bit
cdef inline bint maskHasAny(
    const u64* mask_row, Py_ssize_t src_Q, Py_ssize_t start, int shift, u64 tail, Py_ssize_t Q
) noexcept nogil:
    cdef:
        Py_ssize_t q
        u64 word
    for q in range(Q):
        word = mask_row[start + q] >> shift
        if shift and start + q + 1 < src_Q:
            word |= mask_row[start + q + 1] << (64 - shift)
        if q == Q - 1:
            word &= tail
        if word:
            return True
    return False


### Count missing bits in a bit interval of a packed missing mask
cdef inline u32 maskCount(
    const u64* mask_row, Py_ssize_t src_Q, Py_ssize_t start, int shift, u64 tail, Py_ssize_t Q
) noexcept nogil:
    cdef:
        Py_ssize_t q
        u64 word
        u32 total = 0
    for q in range(Q):
        word = mask_row[start + q] >> shift
        if shift and start + q + 1 < src_Q:
            word |= mask_row[start + q + 1] << (64 - shift)
        if q == Q - 1:
            word &= tail
        if word:
            total += hapla_popcount(word)
    return total


### Pack an adaptive search block once, retaining missing bits for its children
def packWindow(const u8[:, ::1] G, bint missing):
    cdef:
        Py_ssize_t B = G.shape[0], H = G.shape[1], Q = (B + 63) >> 6
        Py_ssize_t h0, T, q, j_beg, bits, t
        bint bad = False
        u64[1024] tmp_x
        u64[1024] tmp_m
    if B <= 0 or H <= 0 or B >= 2**32 - 1 or H >= 2**32:
        raise ValueError("A window must have positive dimensions below uint32 limits")
    cdef:
        u64[:, ::1] X = np.empty((H, Q), dtype=np.uint64)
        u64[:, ::1] M = np.empty((H if missing else 0, Q if missing else 0), dtype=np.uint64)
        const u8* g_ptr = &G[0, 0]
        u64* x_ptr = &X[0, 0]
        u64* m_ptr = &M[0, 0] if missing else NULL
    with nogil:
        for h0 in range(0, H, 1024):
            T = min(1024, H - h0)
            if Q == 1:
                if missing:
                    bad |= hapla_pack_word_missing(g_ptr, H, 0, B, h0, T, x_ptr + h0, m_ptr + h0, NULL)
                else:
                    bad |= hapla_pack_word_complete(g_ptr, H, 0, B, h0, T, x_ptr + h0)
            else:
                for q in range(Q):
                    j_beg = q << 6
                    bits = min(64, B - j_beg)
                    if missing:
                        bad |= hapla_pack_word_missing(g_ptr, H, j_beg, bits, h0, T, tmp_x, tmp_m, NULL)
                        for t in range(T):
                            x_ptr[(h0 + t) * Q + q] = tmp_x[t]
                            m_ptr[(h0 + t) * Q + q] = tmp_m[t]
                    else:
                        bad |= hapla_pack_word_complete(g_ptr, H, j_beg, bits, h0, T, tmp_x)
                        for t in range(T):
                            x_ptr[(h0 + t) * Q + q] = tmp_x[t]
    if bad:
        raise ValueError(
            "Expected binary GT (or 255 for missing). Complete-data flag must be valid"
        )
    return np.asarray(X), np.asarray(M), B


### Count complete haplotypes from a packed missing mask without scanning GT again
def observedWindow(const u64[:, ::1] M, Py_ssize_t beg, Py_ssize_t end):
    cdef:
        Py_ssize_t h, q, first = beg >> 6, last = (end - 1) >> 6, count = 0
        u64 word, low = <u64>-1 << (beg & 63)
        u64 high = (<u64>1 << (end & 63)) - 1 if end & 63 else <u64>-1
        u64 single_mask = low & high
    if beg < 0 or end <= beg or end > M.shape[1] * 64:
        raise ValueError("Invalid packed missing-mask interval")
    with nogil:
        if first == last:
            for h in range(M.shape[0]):
                count += (M[h, first] & single_mask) == 0
        else:
            for h in range(M.shape[0]):
                for q in range(first, last + 1):
                    word = M[h, q]
                    if q == first:
                        word &= low
                    if q == last:
                        word &= high
                    if word:
                        break
                else:
                    count += 1
    return count


##### Clustering Core


### Move allele counts only at set bits of a canonical packed haplotype
cdef inline void moveCounts(
    const u64* x, u32* C, u32* n, int old, int dst, u32 weight, Py_ssize_t B, Py_ssize_t Q
) noexcept nogil:
    cdef:
        u32* c_old = C + <Py_ssize_t>old * B
        u32* c_dst = C + <Py_ssize_t>dst * B
        Py_ssize_t q, base, j
        u64 value
    n[old] -= weight
    n[dst] += weight
    if Q == 1:
        value = x[0]
        while value:
            j = hapla_ctz(value)
            c_old[j] -= weight
            c_dst[j] += weight
            value &= value - 1
    else:
        for q in range(Q):
            value = x[q]
            base = q << 6
            while value:
                j = base + hapla_ctz(value)
                c_old[j] -= weight
                c_dst[j] += weight
                value &= value - 1


### Move one unique pattern between doubly-linked cluster membership lists
cdef inline void listMove(
    u32 i, u8 old, u8 dst, u32* head, u32* prev_u, u32* next_u
) noexcept nogil:
    cdef:
        u32 p = prev_u[i], nx = next_u[i], dh = head[dst]
    if p != EMPTY:
        next_u[p] = nx
    else:
        head[old] = nx
    if nx != EMPTY:
        prev_u[nx] = p
    prev_u[i] = EMPTY
    next_u[i] = dh
    if dh != EMPTY:
        prev_u[dh] = i
    head[dst] = i


### Record a cluster whose allele counts moved since the last median update
cdef inline void markDirty(u8 k, u8* moved, u8* dirty, int* n_dirty) noexcept nogil:
    if not moved[k]:
        moved[k] = 1
        dirty[n_dirty[0]] = k
        n_dirty[0] += 1


### Record a cluster that was born, shifted median, or deactivated since the last assignSplit
cdef inline void markEvent(u8 k, u8* ev_mark, u8* ev_list, int* n_ev) noexcept nogil:
    if not ev_mark[k]:
        ev_mark[k] = 1
        ev_list[n_ev[0]] = k
        n_ev[0] += 1


### Move one pattern between clusters, updating counts, radius, dirty list, and intrusive list
cdef inline void applyMove(
    const u64* X,
    u32* C,
    u32* n,
    const u32* w,
    u8* moved,
    u8* dirty,
    int* n_dirty,
    u8* z,
    const u32* d_vec,
    u32* rad,
    u32* head,
    u32* prev_u,
    u32* next_u,
    Py_ssize_t i,
    u8 old,
    u8 dst,
    Py_ssize_t B,
    Py_ssize_t Q,
) noexcept nogil:
    moveCounts(X + i * Q, C, n, old, dst, w[i], B, Q)
    markDirty(old, moved, dirty, n_dirty)
    markDirty(dst, moved, dirty, n_dirty)
    z[i] = dst
    if d_vec[i] > rad[dst]:
        rad[dst] = d_vec[i]
    listMove(<u32>i, old, dst, head, prev_u, next_u)


### Split triangle-inequality Pass 1 & Pass 2 backed by O(events) incremental active/changed lists
cdef void assignSplit(
    ClusterScratch sc,
    Py_ssize_t U,
    Py_ssize_t B,
    Py_ssize_t Q,
    u32* n,
    u8* active,
    u8* a_old,
    u8* moved,
    u8* dirty,
    int* n_dirty,
    u8* ev_mark,
    u8* ev_list,
    int* n_ev,
    u8* act_idx,
    u8* act_pos,
    u32* pop_R_act,
    int* n_act_p,
    u32* head,
    u32* pop_R,
    u32* rad,
    int slots,
) noexcept nogil:
    cdef:
        u8[256] c_idx
        u32[256] pop_R_chg
        u8[256] shifted_k
        u8[256] deact_k
        int e, ev_cnt = n_ev[0], k, a, pos, last_pos, n_act = n_act_p[0]
        int changed = 0, n_shifted = 0, n_deact = 0
        Py_ssize_t q, cnt, n_hit = 0, idx, i
        u32 rmax = 0
        int64_t lim, bound
        u8 dst, ck, dk, ac, last_k
        bint diff
        u64* R = sc.R
        u64* R_old = sc.R_old
        u64* R_act = sc.R_act
        u64* R_chg = sc.R_chg
        u32* D_cc = sc.D_cc
        u64* X = sc.X
        u32* w = sc.w
        u8* z = sc.z
        u32* d_vec = sc.d
        u32* pop_X = sc.pop_X
        u32* prev_u = sc.prev_u
        u32* next_u = sc.next_u
        u32* hit_idx = sc.hit_idx
        u32* tmp_d0 = sc.tmp_d0
        u8* hit_dst = sc.hit_dst
        u32* C = sc.C

    if ev_cnt == 0:
        return
    n_ev[0] = 0

    # Update active/changed/deactivated sets strictly over events since the previous pass
    for e in range(ev_cnt):
        k = ev_list[e]
        ev_mark[k] = 0
        if active[k]:
            if not a_old[k]:
                a_old[k] = 1
                pos = n_act
                act_idx[pos] = <u8>k
                act_pos[k] = <u8>pos
                n_act += 1
                if Q == 1:
                    R_act[pos] = R[k]
                    R_old[k] = R[k]
                    R_chg[changed] = R[k]
                else:
                    memcpy(R_act + <Py_ssize_t>pos * Q, R + <Py_ssize_t>k * Q, <size_t>Q * sizeof(u64))
                    memcpy(R_old + <Py_ssize_t>k * Q, R + <Py_ssize_t>k * Q, <size_t>Q * sizeof(u64))
                    memcpy(
                        R_chg + <Py_ssize_t>changed * Q, R + <Py_ssize_t>k * Q, <size_t>Q * sizeof(u64)
                    )
                    if Q > 16:
                        pop_R_act[pos] = pop_R[k]
                        pop_R_chg[changed] = pop_R[k]
                c_idx[changed] = <u8>k
                changed += 1
            else:
                if Q == 1:
                    diff = R[k] != R_old[k]
                    if diff:
                        pos = act_pos[k]
                        R_act[pos] = R[k]
                        R_old[k] = R[k]
                        R_chg[changed] = R[k]
                else:
                    diff = False
                    for q in range(Q):
                        if R[k * Q + q] != R_old[k * Q + q]:
                            diff = True
                            R_old[k * Q + q] = R[k * Q + q]
                    if diff:
                        pos = act_pos[k]
                        memcpy(
                            R_act + <Py_ssize_t>pos * Q, R + <Py_ssize_t>k * Q, <size_t>Q * sizeof(u64)
                        )
                        memcpy(
                            R_chg + <Py_ssize_t>changed * Q, R + <Py_ssize_t>k * Q, <size_t>Q * sizeof(u64)
                        )
                        if Q > 16:
                            pop_R_act[pos] = pop_R[k]
                            pop_R_chg[changed] = pop_R[k]
                if diff:
                    c_idx[changed] = <u8>k
                    changed += 1
                    shifted_k[n_shifted] = <u8>k
                    n_shifted += 1
        elif a_old[k]:
            a_old[k] = 0
            pos = act_pos[k]
            last_pos = n_act - 1
            n_act = last_pos
            if pos != last_pos:
                last_k = act_idx[last_pos]
                act_idx[pos] = last_k
                act_pos[last_k] = <u8>pos
                if Q == 1:
                    R_act[pos] = R_act[last_pos]
                else:
                    memcpy(
                        R_act + <Py_ssize_t>pos * Q,
                        R_act + <Py_ssize_t>last_pos * Q,
                        <size_t>Q * sizeof(u64),
                    )
                    if Q > 16:
                        pop_R_act[pos] = pop_R_act[last_pos]
            deact_k[n_deact] = <u8>k
            n_deact += 1
    n_act_p[0] = n_act

    if Q > 1 and changed > 0:
        hapla_update_dcc(
            R_act, R_chg, R_old, act_idx, n_act, c_idx, changed, deact_k, n_deact, D_cc, Q
        )

    # Pass 1a: reassign shifted clusters using Elkan half-distance skip (Q > 1) and triangle bounds
    for k in range(n_shifted):
        ck = shifted_k[k]
        if head[ck] == EMPTY:
            rad[ck] = 0
            continue
        if Q > 1:
            lim = <int64_t>0x7FFFFFFF
            for a in range(n_act):
                ac = act_idx[a]
                if ac != ck:
                    bound = <int64_t>D_cc[<Py_ssize_t>ck * 256 + ac] - (1 if ac > ck else 0)
                    if bound < lim:
                        lim = bound
        else:
            lim = -1
        cnt = hapla_shifted_pass1(
            X, R + <Py_ssize_t>ck * Q, d_vec, next_u, head[ck], lim, Q, hit_idx, tmp_d0, &rmax
        )
        rad[ck] = rmax
        if cnt:
            if Q > 1:
                hapla_best_tri(
                    X, hit_idx, tmp_d0, cnt, NULL, D_cc + <Py_ssize_t>ck * 256,
                    R_act, act_idx, n_act, ck, Q, <u32>B, d_vec, hit_dst,
                )
            elif n_act >= 24 and cnt >= 8:
                hapla_best_tri(
                    X, hit_idx, tmp_d0, cnt, R + <Py_ssize_t>ck * Q, NULL,
                    R_act, act_idx, n_act, ck, Q, <u32>B, d_vec, hit_dst,
                )
            else:
                hapla_best_batch(X, hit_idx, cnt, R_act, act_idx, n_act, <u32>B, d_vec, hit_dst)
            for idx in range(cnt):
                i = hit_idx[idx]
                dst = hit_dst[idx]
                if d_vec[i] > rad[dst]:
                    rad[dst] = d_vec[i]
                if dst != ck:
                    applyMove(
                        X, C, n, w, moved, dirty, n_dirty, z, d_vec, rad, head, prev_u, next_u,
                        i, ck, dst, B, Q,
                    )

    # Pass 1b: reassign deactivated clusters using cached D_cc (Q > 1) or stack bounds
    for k in range(n_deact):
        dk = deact_k[k]
        cnt = 0
        i = head[dk]
        while i != EMPTY:
            hit_idx[cnt] = <u32>i
            tmp_d0[cnt] = d_vec[i]
            cnt += 1
            i = next_u[i]
        rad[dk] = 0
        if cnt:
            if Q > 1:
                hapla_best_tri(
                    X, hit_idx, tmp_d0, cnt, NULL, D_cc + <Py_ssize_t>dk * 256,
                    R_act, act_idx, n_act, -1, Q, <u32>B, d_vec, hit_dst,
                )
            elif n_act >= 24 and cnt >= 8:
                hapla_best_tri(
                    X, hit_idx, tmp_d0, cnt, R_old + <Py_ssize_t>dk * Q, NULL,
                    R_act, act_idx, n_act, -1, Q, <u32>B, d_vec, hit_dst,
                )
            else:
                hapla_best_batch(X, hit_idx, cnt, R_act, act_idx, n_act, <u32>B, d_vec, hit_dst)
            for idx in range(cnt):
                i = hit_idx[idx]
                applyMove(
                    X, C, n, w, moved, dirty, n_dirty, z, d_vec, rad, head, prev_u, next_u,
                    i, dk, hit_dst[idx], B, Q,
                )

    # Pass 2: use D_cc triangle pruning for multiword windows (Q > 1), contiguous scan for Q == 1
    if changed == 0:
        return
    if Q > 1 and n_act >= 16:
        n_hit = hapla_scan_chg_tri(
            X, d_vec, head, next_u, D_cc, R_chg, act_idx, n_act, c_idx, changed, rad,
            hit_idx, hit_dst, Q,
        )
    else:
        n_hit = hapla_scan_chg(
            X, pop_X, d_vec, z, R_chg, pop_R_chg, c_idx, changed,
            changed == 1 and c_idx[0] == slots - 1, hit_idx, hit_dst, U, Q,
        )
    for idx in range(n_hit):
        i = hit_idx[idx]
        applyMove(
            X, C, n, w, moved, dirty, n_dirty, z, d_vec, rad, head, prev_u, next_u,
            i, z[i], hit_dst[idx], B, Q,
        )


### Update medians branchlessly strictly over dirty clusters and emit change events
cdef bint updateMedians(
    u64* R,
    const u32* C,
    const u32* n,
    u8* active,
    u8* moved,
    u8* dirty,
    int* n_dirty,
    u8* ev_mark,
    u8* ev_list,
    int* n_ev,
    u32* pop_R,
    Py_ssize_t B,
    Py_ssize_t Q,
) noexcept nogil:
    cdef:
        int idx, cnt = n_dirty[0], k
        Py_ssize_t q, stop, base
        u32 half, psum
        u64 word
        const u32* crow
        bint changed = False, k_changed
    n_dirty[0] = 0
    for idx in range(cnt):
        k = dirty[idx]
        moved[k] = 0
        if not active[k]:
            continue
        if n[k] == 0:
            active[k] = 0
            markEvent(<u8>k, ev_mark, ev_list, n_ev)
            changed = True
            continue
        half = n[k] >> 1
        crow = C + <Py_ssize_t>k * B
        if Q == 1:
            word = hapla_median_word(crow, B, half)
            if R[k] != word:
                R[k] = word
                markEvent(<u8>k, ev_mark, ev_list, n_ev)
                changed = True
        else:
            psum = 0
            k_changed = False
            for q in range(Q):
                base = q << 6
                stop = min(B, base + 64)
                word = hapla_median_word(crow + base, stop - base, half)
                if R[k * Q + q] != word:
                    R[k * Q + q] = word
                    k_changed = True
                if Q > 16 and word:
                    psum += hapla_popcount(word)
            if Q > 16:
                pop_R[k] = psum
            if k_changed:
                markEvent(<u8>k, ev_mark, ev_list, n_ev)
                changed = True
    return changed


### Remove unsupported clusters one at a time and refine assignments
cdef bint pruneFast(
    ClusterScratch sc,
    Py_ssize_t U,
    Py_ssize_t B,
    Py_ssize_t Q,
    u32* n,
    u8* active,
    u8* a_old,
    u8* moved,
    u8* dirty,
    int* n_dirty,
    u8* ev_mark,
    u8* ev_list,
    int* n_ev,
    u8* act_idx,
    u8* act_pos,
    u32* pop_R_act,
    int* n_act_p,
    u32* head,
    u32* pop_R,
    u32* rad,
    int slots,
    int limit,
    u32 minimum,
) noexcept nogil:
    cdef:
        int a, k, small, na
        u32 low, nk
        bint changed
    small, low = -1, EMPTY
    na = n_act_p[0]
    for a in range(na):
        k = act_idx[a]
        if active[k]:
            nk = n[k]
            if nk < low or (nk == low and k > small):
                small, low = k, nk
    if low >= minimum:
        return True
    for _ in range(limit):
        if low < minimum:
            active[small] = 0
            markEvent(<u8>small, ev_mark, ev_list, n_ev)
        assignSplit(
            sc, U, B, Q, n, active, a_old, moved, dirty, n_dirty, ev_mark, ev_list, n_ev,
            act_idx, act_pos, pop_R_act, n_act_p, head, pop_R, rad, slots,
        )
        changed = updateMedians(
            sc.R, sc.C, n, active, moved, dirty, n_dirty, ev_mark, ev_list, n_ev, pop_R, B, Q
        )
        small, low = -1, EMPTY
        na = n_act_p[0]
        for a in range(na):
            k = act_idx[a]
            if active[k]:
                nk = n[k]
                if nk < low or (nk == low and k > small):
                    small, low = k, nk
        if not changed and low >= minimum:
            return True
    return False


### Cluster deduplicated patterns in sc.X[0..U-1] and populate kept medians and labels
cdef int clusterUnique(
    ClusterScratch sc,
    Py_ssize_t U,
    Py_ssize_t B,
    Py_ssize_t Q,
    Py_ssize_t H_obs,
    const u8* G_first_col,
    Py_ssize_t G_stride,
    u32 d_lim,
    u32 n_min,
    int K_max,
    int n_iter,
    u8* out_kept,
    u64* out_n,
    int* out_K,
    int* out_mode,
    bint* out_capped,
    bint* out_exact,
) noexcept nogil:
    cdef:
        Py_ssize_t i, j, q, cand, base
        int k, slot, it, K = 0, n_dirty = 0, n_ev = 0, n_act = 1
        u32 n_low = EMPTY, wi
        u64 word
        bint recode = False, born, changed, done = False, capped = False
        u64* X = sc.X
        u32* w = sc.w
        u32* sums = sc.sums
        u64* flip = sc.flip
        u32* C = sc.C
        u64* R = sc.R
        u64* R_old = sc.R_old
        u8* z = sc.z
        u32* d_vec = sc.d
        u32* pop_X = sc.pop_X
        u32* prev_u = sc.prev_u
        u32* next_u = sc.next_u
        u8* u_to_label = sc.u_to_label
        u32[256] n
        u8[256] active
        u8[256] a_old
        u8[256] moved
        u8[256] dirty
        u8[256] ev_mark
        u8[256] ev_list
        u8[256] act_idx
        u8[256] act_pos
        u32[256] pop_R_act
        u32[256] head
        u32[256] pop_R
        u32[256] rad
        u8[256] remap
        u32[256] order_small
        u8 old_c

    if U == 1:
        out_kept[0] = 0
        out_n[0] = <u64>H_obs
        u_to_label[0] = 0
        out_K[0] = 1
        out_mode[0] = 0
        out_capped[0] = False
        out_exact[0] = d_lim == 1
        return 0

    # Compute allele counts across unique patterns and orient major alleles to 0
    memset(sums, 0, <size_t>B * sizeof(u32))
    memset(flip, 0, <size_t>Q * sizeof(u64))
    for i in range(U):
        wi = w[i]
        if wi < n_low:
            n_low = wi
        if Q == 1:
            word = X[i]
            while word:
                sums[hapla_ctz(word)] += wi
                word &= word - 1
        else:
            for q in range(Q):
                word = X[i * Q + q]
                base = q << 6
                while word:
                    sums[base + hapla_ctz(word)] += wi
                    word &= word - 1

    for j in range(B):
        if (<u64>sums[j]) * 2 > <u64>H_obs or (
            (<u64>sums[j]) * 2 == <u64>H_obs and G_first_col[j * G_stride]
        ):
            flip[j >> 6] |= <u64>1 << (j & 63)
            sums[j] = <u32>(H_obs - sums[j])
            recode = True

    if recode:
        if Q == 1:
            word = flip[0]
            for i in range(U):
                X[i] ^= word
        else:
            for i in range(U):
                for q in range(Q):
                    X[i * Q + q] ^= flip[q]

    # Exact supported patterns attain zero error in the one-mismatch regime
    if d_lim == 1 and U <= K_max and n_low >= n_min:
        sortSmallPatterns(X, order_small, U, Q)
        for i in range(U):
            k = order_small[i]
            out_kept[i] = <u8>k
            u_to_label[k] = <u8>i
            out_n[i] = <u64>w[k]
        out_K[0] = <int>U
        out_mode[0] = 1
        out_capped[0] = False
        out_exact[0] = True
        return 0

    # Initialize single cluster 0 with all-zero median R[0] = 0
    memset(n, 0, <size_t>K_max * sizeof(u32))
    memset(active, 0, <size_t>K_max)
    memset(a_old, 0, <size_t>K_max)
    memset(moved, 0, <size_t>K_max)
    memset(ev_mark, 0, <size_t>K_max)
    memset(head, 0xFF, <size_t>K_max * sizeof(u32))
    memset(pop_R, 0, <size_t>K_max * sizeof(u32))
    memset(rad, 0, <size_t>K_max * sizeof(u32))
    memset(R, 0, <size_t>Q * sizeof(u64))
    memset(R_old, 0, <size_t>Q * sizeof(u64))
    memset(sc.R_act, 0, <size_t>Q * sizeof(u64))
    memcpy(C, sums, <size_t>B * sizeof(u32))
    sc.D_cc[0] = 0

    slot = 1
    active[0] = a_old[0] = 1
    act_idx[0] = 0
    act_pos[0] = 0
    pop_R_act[0] = 0
    n[0] = <u32>H_obs

    # Iteration 0: R[0] == 0 so d_vec[i] == popcount(X[i])
    memset(z, 0, <size_t>U)
    if Q > 16:
        hapla_pop_rows(X, pop_X, U, Q)
        memcpy(d_vec, pop_X, <size_t>U * sizeof(u32))
    else:
        hapla_pop_rows(X, d_vec, U, Q)
    rad[0] = hapla_max_u32(d_vec, U)
    head[0] = 0
    for i in range(U):
        prev_u[i] = <u32>(i - 1) if i > 0 else EMPTY
        next_u[i] = <u32>(i + 1) if i + 1 < U else EMPTY

    # Growth loop
    for it in range(n_iter):
        if it > 0:
            assignSplit(
                sc, U, B, Q, n, active, a_old, moved, dirty, &n_dirty, ev_mark, ev_list, &n_ev,
                act_idx, act_pos, pop_R_act, &n_act, head, pop_R, rad, slot,
            )
        cand = -1
        if slot < K_max:
            cand = hapla_furthest(X, w, d_vec, U, Q, d_lim)
        elif not capped and hapla_max_u32(d_vec, U) >= d_lim:
            capped = True
        born = cand >= 0
        if born:
            old_c = z[cand]
            memset(C + <Py_ssize_t>slot * B, 0, <size_t>B * sizeof(u32))
            moveCounts(X + cand * Q, C, n, old_c, slot, w[cand], B, Q)
            if Q == 1:
                R[slot] = X[cand]
                R_old[slot] = 0
            else:
                memcpy(R + <Py_ssize_t>slot * Q, X + cand * Q, <size_t>Q * sizeof(u64))
                memset(R_old + <Py_ssize_t>slot * Q, 0, <size_t>Q * sizeof(u64))
                if Q > 16:
                    pop_R[slot] = pop_X[cand]
            markDirty(old_c, moved, dirty, &n_dirty)
            z[cand] = <u8>slot
            d_vec[cand] = 0
            rad[slot] = 0
            listMove(<u32>cand, old_c, <u8>slot, head, prev_u, next_u)
            active[slot] = 1
            a_old[slot] = 0
            markEvent(<u8>slot, ev_mark, ev_list, &n_ev)
            slot += 1
        changed = updateMedians(
            R, C, n, active, moved, dirty, &n_dirty, ev_mark, ev_list, &n_ev, pop_R, B, Q
        )
        if not born and not changed:
            done = True
            break
    if not done:
        return 1

    # Pruning loop
    if not pruneFast(
        sc, U, B, Q, n, active, a_old, moved, dirty, &n_dirty, ev_mark, ev_list, &n_ev,
        act_idx, act_pos, pop_R_act, &n_act, head, pop_R, rad, slot, n_iter, n_min,
    ):
        return 2

    for k in range(slot):
        if active[k]:
            out_kept[K] = <u8>k
            remap[k] = <u8>K
            out_n[K] = <u64>n[k]
            K += 1
    for i in range(U):
        u_to_label[i] = remap[z[i]]
    out_K[0] = K
    out_mode[0] = 2
    out_capped[0] = capped
    out_exact[0] = False
    return 0


### Export unflipped medians and counts directly into caller output buffers
cdef void exportClusterOutput(
    ClusterScratch sc,
    Py_ssize_t B,
    Py_ssize_t Q,
    int K,
    int mode,
    const u8* kept,
    const u64* out_n,
    u8* R_out,
    u64* C_out,
) noexcept nogil:
    cdef:
        Py_ssize_t i, j, q, base, stop
        int k
        u32 val
        u64 word, fw, ni
    if mode == 0:
        ni = out_n[0]
        for j in range(B):
            val = <u32>((sc.X[j >> 6] >> (j & 63)) & 1)
            R_out[j] = <u8>val
            C_out[j] = ni if val else 0
    elif mode == 1:
        for i in range(K):
            k = kept[i]
            ni = out_n[i]
            for q in range(Q):
                base = q << 6
                stop = min(B, base + 64)
                word = sc.X[<Py_ssize_t>k * Q + q] ^ sc.flip[q]
                for j in range(base, stop):
                    val = <u32>((word >> (j - base)) & 1)
                    R_out[i * B + j] = <u8>val
                    C_out[i * B + j] = ni if val else 0
    else:
        for i in range(K):
            k = kept[i]
            ni = out_n[i]
            for q in range(Q):
                base = q << 6
                stop = min(B, base + 64)
                word = sc.R[<Py_ssize_t>k * Q + q] ^ sc.flip[q]
                fw = sc.flip[q]
                for j in range(base, stop):
                    R_out[i * B + j] = <u8>((word >> (j - base)) & 1)
                    if (fw >> (j - base)) & 1:
                        C_out[i * B + j] = ni - <u64>sc.C[<Py_ssize_t>k * B + j]
                    else:
                        C_out[i * B + j] = <u64>sc.C[<Py_ssize_t>k * B + j]


### Expand per-pattern labels into haplotype output buffer
cdef inline void expandLabels(
    ClusterScratch sc, Py_ssize_t H, Py_ssize_t H_obs, int K, u8* labels_ptr
) noexcept nogil:
    cdef:
        Py_ssize_t h
        u32 inv
        u32* inverse = sc.inverse
        u8* u_to_label = sc.u_to_label
    if H_obs == H:
        if K == 1:
            memset(labels_ptr, 0, <size_t>H)
        else:
            for h in range(H):
                labels_ptr[h] = u_to_label[inverse[h]]
    else:
        for h in range(H):
            inv = inverse[h]
            labels_ptr[h] = 255 if inv == EMPTY else u_to_label[inv]


##### Direct and Pre-Packed Deduplication


### Deduplicate G directly into sc using L1-tiled bit-packing and hashing
cdef int packAndDedupDirect(
    ClusterScratch sc,
    const u8* g_ptr,
    Py_ssize_t B,
    Py_ssize_t H,
    Py_ssize_t Q,
    bint missing,
    Py_ssize_t* out_U,
    Py_ssize_t* out_H_obs,
    Py_ssize_t* out_first,
) noexcept nogil:
    cdef:
        Py_ssize_t h0, T, t, h, q, j_beg, bits, U = 0, H_obs = 0, first = -1
        Py_ssize_t ht_cap = 0, tile_T, u
        int ht_shift = 0, bad = 0
        bint direct = (B <= 10)
        u64[1024] tile_q1
        u8[1024] tile_miss
        u64* tile_x
        u32* inverse
        u32* slots
    if _grow(<void**>&sc.inverse, &sc.cap_H, H, sizeof(u32)) < 0:
        return -1
    if initDedupTable(sc, B, Q, H, direct, &ht_cap, &ht_shift) < 0:
        return -1
    inverse = sc.inverse
    slots = sc.ht_slots

    if Q == 1:
        for h0 in range(0, H, 1024):
            T = min(1024, H - h0)
            if missing:
                memset(tile_miss, 0, <size_t>T)
                bad |= hapla_pack_word_missing(g_ptr, H, 0, B, h0, T, tile_q1, NULL, tile_miss)
                if bad:
                    return -2
                if direct:
                    for t in range(T):
                        h = h0 + t
                        if tile_miss[t]:
                            inverse[h] = EMPTY
                        else:
                            if first < 0:
                                first = h
                            H_obs += 1
                            inverse[h] = insertDirect(sc, slots, tile_q1[t], 1, &U)
                else:
                    for t in range(T):
                        h = h0 + t
                        if tile_miss[t]:
                            inverse[h] = EMPTY
                        else:
                            if first < 0:
                                first = h
                            H_obs += 1
                            u = insertQ1(sc, tile_q1[t], 1, &U, &ht_cap, &ht_shift)
                            if u < 0:
                                return -1
                            inverse[h] = <u32>u
            else:
                bad |= hapla_pack_word_complete(g_ptr, H, 0, B, h0, T, tile_q1)
                if bad:
                    return -2
                if first < 0:
                    first = 0
                H_obs += T
                if direct:
                    for t in range(T):
                        inverse[h0 + t] = insertDirect(sc, slots, tile_q1[t], 1, &U)
                else:
                    for t in range(T):
                        u = insertQ1(sc, tile_q1[t], 1, &U, &ht_cap, &ht_shift)
                        if u < 0:
                            return -1
                        inverse[h0 + t] = <u32>u
    else:
        tile_T = max(16, min(1024, 4096 // Q))
        if _grow(<void**>&sc.tile_x, &sc.cap_tile, tile_T * Q, sizeof(u64)) < 0:
            return -1
        tile_x = sc.tile_x
        h0 = 0
        while h0 < H:
            T = min(tile_T, H - h0)
            if missing:
                memset(tile_miss, 0, <size_t>T)
            for q in range(Q):
                j_beg = q << 6
                bits = min(64, B - j_beg)
                if missing:
                    bad |= hapla_pack_word_missing(
                        g_ptr, H, j_beg, bits, h0, T, tile_q1, NULL, tile_miss
                    )
                else:
                    bad |= hapla_pack_word_complete(g_ptr, H, j_beg, bits, h0, T, tile_q1)
                if bad:
                    return -2
                for t in range(T):
                    tile_x[t * Q + q] = tile_q1[t]
            for t in range(T):
                h = h0 + t
                if missing and tile_miss[t]:
                    inverse[h] = EMPTY
                    continue
                if first < 0:
                    first = h
                H_obs += 1
                u = insertMulti(sc, tile_x + t * Q, Q, 1, &U, &ht_cap, &ht_shift)
                if u < 0:
                    return -1
                inverse[h] = <u32>u
            h0 += tile_T
    if bad:
        return -2
    out_U[0] = U
    out_H_obs[0] = H_obs
    out_first[0] = first
    return 0


### Deduplicate a bit slice [offset, offset + B) from pre-packed (src, mask)
cdef int dedupFromPacked(
    ClusterScratch sc,
    const u64* src_ptr,
    const u64* mask_ptr,
    Py_ssize_t src_Q,
    Py_ssize_t H,
    Py_ssize_t B,
    Py_ssize_t Q,
    Py_ssize_t offset,
    bint missing,
    Py_ssize_t* out_U,
    Py_ssize_t* out_H_obs,
    Py_ssize_t* out_first,
) noexcept nogil:
    cdef:
        Py_ssize_t h, start = offset >> 6, U = 0, H_obs = 0, first = -1, ht_cap = 0, u
        int shift = <int>(offset & 63), ht_shift = 0
        u64 tail = (<u64>1 << (B & 63)) - 1 if B & 63 else <u64>-1
        u64 word
        bint direct = (B <= 10)
        u32* inverse
        u32* slots
        u64* tmp_w = NULL
    if _grow(<void**>&sc.inverse, &sc.cap_H, H, sizeof(u32)) < 0:
        return -1
    if initDedupTable(sc, B, Q, H, direct, &ht_cap, &ht_shift) < 0:
        return -1
    if Q > 1:
        if _grow(<void**>&sc.tile_x, &sc.cap_tile, Q, sizeof(u64)) < 0:
            return -1
        tmp_w = sc.tile_x
    inverse = sc.inverse
    slots = sc.ht_slots

    for h in range(H):
        if missing:
            if src_Q == 1:
                if (mask_ptr[h] >> shift) & tail:
                    inverse[h] = EMPTY
                    continue
            elif maskHasAny(mask_ptr + h * src_Q, src_Q, start, shift, tail, Q):
                inverse[h] = EMPTY
                continue
        if first < 0:
            first = h
        H_obs += 1
        if Q == 1:
            word = (
                (src_ptr[h] >> shift) & tail
                if src_Q == 1
                else sliceOneWord(src_ptr + h * src_Q, src_Q, start, shift, tail)
            )
            if direct:
                inverse[h] = insertDirect(sc, slots, word, 1, &U)
            else:
                u = insertQ1(sc, word, 1, &U, &ht_cap, &ht_shift)
                if u < 0:
                    return -1
                inverse[h] = <u32>u
        else:
            sliceWords(src_ptr + h * src_Q, src_Q, start, shift, tail, Q, tmp_w)
            u = insertMulti(sc, tmp_w, Q, 1, &U, &ht_cap, &ht_shift)
            if u < 0:
                return -1
            inverse[h] = <u32>u
    out_U[0] = U
    out_H_obs[0] = H_obs
    out_first[0] = first
    return 0


### Validate shared window dimensions and clustering hyperparameters
cdef int validateClusterParams(
    Py_ssize_t B,
    Py_ssize_t H,
    double alpha,
    double min_freq,
    object min_mac,
    int K_max,
    object n_iter,
) except -1:
    if B <= 0 or H <= 0 or B >= 2**32 - 1 or H >= 2**32:
        raise ValueError("A window must have positive dimensions below uint32 limits")
    if not math.isfinite(alpha) or not 0 <= alpha < 1:
        raise ValueError("alpha must be in [0, 1)")
    if not math.isfinite(min_freq) or not 0 <= min_freq < 1:
        raise ValueError("min_freq must be in [0, 1)")
    if (
        not 1 <= K_max <= 255
        or not isinstance(n_iter, (int, np.integer))
        or isinstance(n_iter, bool)
        or not 1 <= n_iter <= 2**31 - 1
    ):
        raise ValueError("Use 1..255 clusters and a 32-bit positive iteration limit")
    if not isinstance(min_mac, (int, np.integer)) or isinstance(min_mac, bool) or min_mac < 1:
        raise ValueError("min_mac must be a positive integer")
    return 0


### Run one window fit fully nogil, leaving export state ready in sc
cdef int fitCoreNogil(
    ClusterScratch sc,
    const u8* g_ptr,
    Py_ssize_t B,
    Py_ssize_t H,
    bint missing,
    const u64* src_ptr,
    const u64* mask_ptr,
    Py_ssize_t src_Q,
    Py_ssize_t offset,
    double alpha,
    double min_freq,
    u64 min_mac_u,
    int K_max,
    int max_iter,
    u8* labels_ptr,
    u8* out_kept,
    u64* out_n,
    int* out_K,
    int* out_mode,
    Py_ssize_t* out_H_obs,
    bint* out_capped,
    bint* out_exact,
) noexcept nogil:
    cdef:
        Py_ssize_t Q = (B + 63) >> 6, U = 0, H_obs = 0, first = -1
        int status
        u32 d_lim, n_min
        u64 freq_min
    if src_ptr != NULL:
        status = dedupFromPacked(
            sc, src_ptr, mask_ptr, src_Q, H, B, Q, offset, missing, &U, &H_obs, &first
        )
    else:
        status = packAndDedupDirect(sc, g_ptr, B, H, Q, missing, &U, &H_obs, &first)
    if status < 0:
        return status
    out_H_obs[0] = H_obs
    if H_obs == 0:
        memset(labels_ptr, 255, <size_t>H)
        out_K[0] = 0
        out_mode[0] = 0
        out_capped[0] = False
        out_exact[0] = False
        return 0
    if min_mac_u > <u64>H_obs:
        return -3
    freq_min = <u64>ceil(<double>H_obs * min_freq)
    n_min = <u32>(min_mac_u if min_mac_u >= freq_min else freq_min)
    d_lim = <u32>max(<u64>1, <u64>ceil(alpha * <double>B))
    if sc.ensureBQ(B, Q, K_max) < 0:
        return -1
    status = clusterUnique(
        sc, U, B, Q, H_obs, g_ptr + first, H, d_lim, n_min, K_max, max_iter,
        out_kept, out_n, out_K, out_mode, out_capped, out_exact,
    )
    if status == 0:
        expandLabels(sc, H, H_obs, out_K[0], labels_ptr)
    return status


### Deduplicate observed haplotypes, grow medians, and prune to convergence
def fitWindow(
    const u8[:, ::1] G,
    double alpha = 0,
    double min_freq = 0.001,
    min_mac=5,
    int K_max = 255,
    n_iter=1000,
    bint missing = True,
    packed=None,
    Py_ssize_t offset = 0,
    ClusterScratch scratch = None,
):
    cdef:
        Py_ssize_t B = G.shape[0], H = G.shape[1], Q = (B + 63) >> 6
        Py_ssize_t H_obs = 0, stop, src_Q = 0
        int K = 0, mode = 0, status = 0, max_iter
        u64 min_mac_u
        u8[256] out_kept
        u64[256] out_n
        bint capped = False, exact = False
        const u64[:, ::1] src, mask
        const u64* src_ptr = NULL
        const u64* mask_ptr = NULL
        const u8* g_ptr = &G[0, 0] if B > 0 and H > 0 else NULL
        ClusterScratch sc = ClusterScratch() if scratch is None else scratch

    validateClusterParams(B, H, alpha, min_freq, min_mac, K_max, n_iter)
    max_iter = int(n_iter)
    min_mac_u = <u64>(H + 1) if min_mac > H else <u64>int(min_mac)

    if packed is not None:
        src, mask, stop = packed
        src_Q = src.shape[1]
        if (
            offset < 0
            or offset > stop
            or B > stop - offset
            or src.shape[0] != H
            or src_Q != (stop + 63) >> 6
            or (missing and (mask.shape[0] != H or mask.shape[1] != src_Q))
        ):
            raise ValueError("Packed block and window dimensions differ")
        src_ptr = &src[0, 0]
        if missing:
            mask_ptr = &mask[0, 0]

    cdef u8[::1] labels = np.empty(H, dtype=np.uint8)
    with nogil:
        status = fitCoreNogil(
            sc, g_ptr, B, H, missing, src_ptr, mask_ptr, src_Q, offset,
            alpha, min_freq, min_mac_u, K_max, max_iter, &labels[0],
            out_kept, out_n, &K, &mode, &H_obs, &capped, &exact,
        )
    if status == -1:
        raise MemoryError("Cannot allocate clustering workspace")
    if status == -2:
        raise ValueError(
            "Expected binary GT (or 255 for missing). Complete-data flag must be valid"
        )
    if status == -3:
        raise ValueError("Minimum cluster count exceeds the observed haplotypes in this window")
    if status == 1:
        raise RuntimeError(f"Growth did not converge within {n_iter} iterations")
    if status == 2:
        raise RuntimeError(f"Pruning did not converge within {n_iter} iterations")

    cdef:
        u8[:, ::1] R_out = np.empty((K, B), dtype=np.uint8)
        u64[:, ::1] C_out = np.empty((K, B), dtype=np.uint64)
        u64[::1] n_out = np.empty(K, dtype=np.uint64)
    if K > 0:
        with nogil:
            exportClusterOutput(sc, B, Q, K, mode, out_kept, out_n, &R_out[0, 0], &C_out[0, 0])
            memcpy(&n_out[0], out_n, <size_t>K * sizeof(u64))
    return dict(
        labels=np.asarray(labels),
        medians=np.asarray(R_out),
        counts=np.asarray(C_out),
        sizes=np.asarray(n_out),
        stats=dict(missing=H - H_obs, K=K, capped=bool(capped), exact=bool(exact)),
    )


##### Adaptive MDL Window Selection


### Encode a positive integer with an Elias gamma code
cdef inline double gammaBits(u64 n) noexcept nogil:
    cdef double bits = 1
    while n > 1:
        n >>= 1
        bits += 2
    return bits


### Compute a combinatorial code length without rounding small residual counts
cdef inline double chooseBits(u64 n, u64 k) noexcept nogil:
    cdef:
        u64 j
        double bits = 0
    k = min(k, n - k)
    if k <= 32:
        for j in range(k):
            bits += log2(<double>(n - j) / <double>(j + 1))
        return bits
    return max(
        0.0,
        (lgamma(<double>n + 1) - lgamma(<double>k + 1) - lgamma(<double>(n - k) + 1))
        * 1.4426950408889634,
    )


### Compute MDL code length directly from fitted cluster summary arrays
cdef inline double codeLengthFromCounts(
    Py_ssize_t B, Py_ssize_t K, u64 total, u64 lost, const u8* R, const u64* C, const u64* n
) noexcept nogil:
    cdef:
        Py_ssize_t k, j
        u64 errors, cells, nk
        double bits = <double>lost + gammaBits(<u64>B) + gammaBits(<u64>(K + 1)) + <double>K * B
        double assignments
    if K:
        bits += chooseBits(total - 1, <u64>(K - 1))
        assignments = lgamma(<double>total + 1)
        for k in range(K):
            nk = n[k]
            assignments -= lgamma(<double>nk + 1)
            errors = 0
            for j in range(B):
                errors += nk - C[k * B + j] if R[k * B + j] else C[k * B + j]
            cells = <u64>B * nk
            bits += 1
            if errors:
                bits += log2(<double>cells) + chooseBits(cells, errors)
        bits += max(0.0, assignments * 1.4426950408889634)
    return bits


### Score a fitted dictionary, assignments, residuals, and incomplete haplotypes
def windowCost(
    const u8[:, ::1] G,
    const u8[::1] labels,
    const u8[:, ::1] R,
    const u64[:, ::1] C,
    const u64[::1] n,
):
    cdef:
        Py_ssize_t B = G.shape[0], H = G.shape[1], K = R.shape[0]
        Py_ssize_t j, h, k, n_miss = 0, m
        Py_ssize_t[255] obs
        u64 total = 0, lost = 0
        u8 z, value
        double bits = 0
        bint bad = False
        u32* miss_list = NULL
    if B <= 0 or H <= 0 or B >= 2**32 - 1 or H >= 2**32:
        raise ValueError("A window must have positive dimensions below uint32 limits")
    if (
        K > 255
        or labels.shape[0] != H
        or R.shape[1] != B
        or C.shape[0] != K
        or C.shape[1] != B
        or n.shape[0] != K
    ):
        raise ValueError("Window, label, median, and count dimensions differ")
    with nogil:
        for k in range(K):
            obs[k] = 0
        for h in range(H):
            z = labels[h]
            if z == 255:
                n_miss += 1
            elif z < K:
                obs[z] += 1
            else:
                bad = True
        if not bad and n_miss > 0:
            miss_list = <u32*>malloc(<size_t>n_miss * sizeof(u32))
            if miss_list != NULL:
                m = 0
                for h in range(H):
                    if labels[h] == 255:
                        miss_list[m] = <u32>h
                        m += 1
                for j in range(B):
                    for m in range(n_miss):
                        value = G[j, miss_list[m]]
                        if value <= 1:
                            lost += 1
                        elif value != 255:
                            bad = True
                free(miss_list)
            else:
                for h in range(H):
                    if labels[h] == 255:
                        for j in range(B):
                            value = G[j, h]
                            if value <= 1:
                                lost += 1
                            elif value != 255:
                                bad = True
        for k in range(K):
            if n[k] == 0 or n[k] != <u64>obs[k]:
                bad = True
            total += obs[k]
            for j in range(B):
                if C[k, j] > n[k] or R[k, j] > 1:
                    bad = True
    if bad:
        raise ValueError("Invalid cluster labels, medians, counts, or incomplete GT")
    with nogil:
        bits = codeLengthFromCounts(
            B, K, total, lost, &R[0, 0] if K else NULL, &C[0, 0] if K else NULL, &n[0] if K else NULL
        )
    return bits, lost


### Pack root adaptive block once: deduplicate complete haplotypes and isolate incomplete ones
cdef int buildAdaptiveRoot(
    ClusterScratch sc,
    const u8* g_ptr,
    Py_ssize_t B_root,
    Py_ssize_t H,
    Py_ssize_t Q_root,
    bint missing,
    Py_ssize_t* out_U_root,
    Py_ssize_t* out_H_miss,
    Py_ssize_t* out_first_complete,
) noexcept nogil:
    cdef:
        Py_ssize_t h0, T, t, h, q, j_beg, bits, U = 0, H_miss = 0, first_c = -1
        Py_ssize_t ht_cap = 0, tile_T, u, miss_cap = 0
        int ht_shift = 0, bad = 0
        u64[1024] tile_q1
        u64[1024] tile_m1
        u8[1024] tile_miss
        u64* tile_x = NULL
        u64* tile_m = NULL
        u32* root_inv
    if sc.ensureRoot(H, min(H, 1024), Q_root) < 0:
        return -1
    if initDedupTable(sc, B_root, Q_root, H, False, &ht_cap, &ht_shift) < 0:
        return -1
    root_inv = sc.root_inv
    if missing:
        miss_cap = min(H, 64)
        if sc.ensureMiss(miss_cap, Q_root) < 0:
            return -1

    if Q_root == 1:
        for h0 in range(0, H, 1024):
            T = min(1024, H - h0)
            if missing:
                memset(tile_miss, 0, <size_t>T)
                bad |= hapla_pack_word_missing(
                    g_ptr, H, 0, B_root, h0, T, tile_q1, tile_m1, tile_miss
                )
            else:
                bad |= hapla_pack_word_complete(g_ptr, H, 0, B_root, h0, T, tile_q1)
            for t in range(T):
                h = h0 + t
                if missing and tile_miss[t]:
                    root_inv[h] = EMPTY
                    if H_miss >= miss_cap:
                        miss_cap = max(<Py_ssize_t>64, miss_cap << 1)
                        if sc.ensureMiss(miss_cap, 1) < 0:
                            return -1
                    sc.miss_idx[H_miss] = <u32>h
                    sc.miss_X[H_miss] = tile_q1[t]
                    sc.miss_M[H_miss] = tile_m1[t]
                    H_miss += 1
                else:
                    if first_c < 0:
                        first_c = h
                    u = insertQ1(sc, tile_q1[t], 1, &U, &ht_cap, &ht_shift)
                    if u < 0:
                        return -1
                    root_inv[h] = <u32>u
    else:
        tile_T = max(16, min(1024, 4096 // Q_root))
        if _grow(<void**>&sc.tile_x, &sc.cap_tile, tile_T * Q_root * (2 if missing else 1), sizeof(u64)) < 0:
            return -1
        tile_x = sc.tile_x
        if missing:
            tile_m = tile_x + tile_T * Q_root
        h0 = 0
        while h0 < H:
            T = min(tile_T, H - h0)
            if missing:
                memset(tile_miss, 0, <size_t>T)
            for q in range(Q_root):
                j_beg = q << 6
                bits = min(64, B_root - j_beg)
                if missing:
                    bad |= hapla_pack_word_missing(
                        g_ptr, H, j_beg, bits, h0, T, tile_q1, tile_m1, tile_miss
                    )
                    for t in range(T):
                        tile_x[t * Q_root + q] = tile_q1[t]
                        tile_m[t * Q_root + q] = tile_m1[t]
                else:
                    bad |= hapla_pack_word_complete(g_ptr, H, j_beg, bits, h0, T, tile_q1)
                    for t in range(T):
                        tile_x[t * Q_root + q] = tile_q1[t]
            for t in range(T):
                h = h0 + t
                if missing and tile_miss[t]:
                    root_inv[h] = EMPTY
                    if H_miss >= miss_cap:
                        miss_cap = max(<Py_ssize_t>64, miss_cap << 1)
                        if sc.ensureMiss(miss_cap, Q_root) < 0:
                            return -1
                    sc.miss_idx[H_miss] = <u32>h
                    memcpy(sc.miss_X + H_miss * Q_root, tile_x + t * Q_root, <size_t>Q_root * sizeof(u64))
                    memcpy(sc.miss_M + H_miss * Q_root, tile_m + t * Q_root, <size_t>Q_root * sizeof(u64))
                    H_miss += 1
                else:
                    if first_c < 0:
                        first_c = h
                    u = insertMulti(sc, tile_x + t * Q_root, Q_root, 1, &U, &ht_cap, &ht_shift)
                    if u < 0:
                        return -1
                    root_inv[h] = <u32>u
            h0 += tile_T
    if bad:
        return -2
    if sc.ensureRoot(H, max(<Py_ssize_t>1, U), Q_root) < 0:
        return -1
    if U > 0:
        memcpy(sc.root_X, sc.X, <size_t>(U * Q_root) * sizeof(u64))
        memcpy(sc.root_w, sc.w, <size_t>U * sizeof(u32))
    out_U_root[0] = U
    out_H_miss[0] = H_miss
    out_first_complete[0] = first_c
    return 0


### Compute MDL code length directly from cluster workspace without flipping buffers
cdef inline double codeLengthFromCluster(
    ClusterScratch sc,
    Py_ssize_t B,
    Py_ssize_t Q,
    int K,
    int mode,
    u64 total,
    u64 lost,
    const u8* kept,
    const u64* n,
) noexcept nogil:
    cdef:
        Py_ssize_t i, j, q, base, stop
        int k
        u64 errors, cells, nk, word
        double bits = <double>lost + gammaBits(<u64>B) + gammaBits(<u64>(K + 1)) + <double>K * B
        double assignments
    if K:
        bits += chooseBits(total - 1, <u64>(K - 1))
        assignments = lgamma(<double>total + 1)
        if mode < 2:
            for i in range(K):
                assignments -= lgamma(<double>n[i] + 1)
                bits += 1
        else:
            for i in range(K):
                k = kept[i]
                nk = n[i]
                assignments -= lgamma(<double>nk + 1)
                errors = 0
                for q in range(Q):
                    base = q << 6
                    stop = min(B, base + 64)
                    word = sc.R[<Py_ssize_t>k * Q + q]
                    for j in range(base, stop):
                        if (word >> (j - base)) & 1:
                            errors += nk - <u64>sc.C[<Py_ssize_t>k * B + j]
                        else:
                            errors += <u64>sc.C[<Py_ssize_t>k * B + j]
                cells = <u64>B * nk
                bits += 1
                if errors:
                    bits += log2(<double>cells) + chooseBits(cells, errors)
        bits += max(0.0, assignments * 1.4426950408889634)
    return bits


### Exact lower bound on MDL bits for any feasible partition of length B
cdef inline double adaptiveLowerBound(Py_ssize_t B, Py_ssize_t H_miss) noexcept nogil:
    if H_miss == 0:
        return gammaBits(<u64>B) + <double>B + 4.0
    return gammaBits(<u64>B) + 1.0


### Fit one adaptive interval [beg, end) purely nogil and push compact state onto sc's arena
### Returns: 1 feasible (pushed), 0 infeasible, -1 OOM, -2 growth limit, -3 prune limit
cdef int fitAdaptiveNode(
    ClusterScratch sc,
    const u8* g_ptr,
    Py_ssize_t B_root,
    Py_ssize_t H,
    Py_ssize_t Q_root,
    Py_ssize_t U_root,
    Py_ssize_t H_miss,
    Py_ssize_t first_complete,
    Py_ssize_t beg,
    Py_ssize_t end,
    Py_ssize_t par_x_off,
    Py_ssize_t par_w_off,
    Py_ssize_t par_m_off,
    Py_ssize_t par_beg,
    Py_ssize_t par_Q,
    Py_ssize_t U_par,
    bint can_split,
    double alpha,
    double min_freq,
    u64 min_mac,
    int K_max,
    int n_iter,
    double* out_cost,
    u64* out_lost,
    bint* out_stop_early,
    bint* out_pushed,
    Py_ssize_t* out_cx_off,
    Py_ssize_t* out_cw_off,
    Py_ssize_t* out_cm_off,
    Py_ssize_t* out_U_c,
) noexcept nogil:
    cdef:
        Py_ssize_t B = end - beg, Q = (B + 63) >> 6, r_start = beg >> 6
        Py_ssize_t p_rel = beg - par_beg, p_start = p_rel >> 6
        int r_shift = <int>(beg & 63), p_shift = <int>(p_rel & 63)
        int ht_shift = 0, K = 0, mode = 0, status = 0, k
        u64 tail = (<u64>1 << (B & 63)) - 1 if B & 63 else <u64>-1
        Py_ssize_t U = 0, U_c = 0, H_obs = 0, first = first_complete, u, m, q, i, ht_cap = 0, cu
        Py_ssize_t cx_off = 0, cw_off = 0, cm_off = 0
        u64 word, mword, lost = 0, freq_min
        u8[256] out_kept
        u64[256] out_n
        u32 d_lim, n_min, mc
        bint capped = False, exact = False, direct = (B <= 10), is_root = (beg == 0 and end == B_root)
        bint pushed = False
        const u64* par_X
        const u32* par_w
        const u32* par_map
        u32* slots
        u64* tmp_w = NULL
        double cost
        Py_ssize_t need_u8, need_u32, need_u64, u8_off, u32_off, u64_off
        u8* dst_u8
        u32* dst_u32
        u64* dst_u64
        AdaptiveNode* node

    out_stop_early[0] = False
    out_pushed[0] = False
    if is_root:
        U = U_root
        H_obs = H - H_miss
        if U > 0:
            if sc.ensureUnique(U, Q_root) < 0:
                return -1
            memcpy(sc.X, sc.root_X, <size_t>(U * Q_root) * sizeof(u64))
            memcpy(sc.w, sc.root_w, <size_t>U * sizeof(u32))
        for m in range(H_miss):
            if Q_root == 1:
                lost += <u64>B - hapla_popcount(sc.miss_M[m])
            else:
                mc = maskCount(sc.miss_M + m * Q_root, Q_root, 0, 0, tail, Q)
                lost += <u64>(B - mc)
    elif U_par + H_miss > 0:
        if initDedupTable(sc, B, Q, (U_par + H_miss) * 2, direct, &ht_cap, &ht_shift) < 0:
            return -1
        if Q > 1:
            if _grow(<void**>&sc.tile_x, &sc.cap_tile, Q, sizeof(u64)) < 0:
                return -1
            tmp_w = sc.tile_x
        slots = sc.ht_slots
        par_X = sc.root_X if par_x_off < 0 else (sc.par_X + par_x_off)
        par_w = sc.root_w if par_w_off < 0 else (sc.par_w + par_w_off)

        if Q == 1 and par_Q == 1:
            if direct:
                for u in range(U_par):
                    word = (par_X[u] >> p_shift) & tail
                    H_obs += par_w[u]
                    sc.root_to_child[u] = insertDirect(sc, slots, word, par_w[u], &U)
            else:
                for u in range(U_par):
                    word = (par_X[u] >> p_shift) & tail
                    H_obs += par_w[u]
                    cu = insertQ1(sc, word, par_w[u], &U, &ht_cap, &ht_shift)
                    if cu < 0:
                        return -1
                    sc.root_to_child[u] = <u32>cu
        elif Q == 1:
            for u in range(U_par):
                word = sliceOneWord(par_X + u * par_Q, par_Q, p_start, p_shift, tail)
                H_obs += par_w[u]
                if direct:
                    sc.root_to_child[u] = insertDirect(sc, slots, word, par_w[u], &U)
                else:
                    cu = insertQ1(sc, word, par_w[u], &U, &ht_cap, &ht_shift)
                    if cu < 0:
                        return -1
                    sc.root_to_child[u] = <u32>cu
        else:
            for u in range(U_par):
                sliceWords(par_X + u * par_Q, par_Q, p_start, p_shift, tail, Q, tmp_w)
                H_obs += par_w[u]
                cu = insertMulti(sc, tmp_w, Q, par_w[u], &U, &ht_cap, &ht_shift)
                if cu < 0:
                    return -1
                sc.root_to_child[u] = <u32>cu

        U_c = U
        if can_split and U_c > 0 and (U_c <= ((U_par * 3) >> 2) or Q < par_Q):
            if sc.ensurePar(U_c * Q, U_c, U_root) < 0:
                return -1
            cx_off = sc.par_X_n
            cw_off = sc.par_w_n
            cm_off = sc.par_map_n
            memcpy(sc.par_X + cx_off, sc.X, <size_t>(U_c * Q) * sizeof(u64))
            memcpy(sc.par_w + cw_off, sc.w, <size_t>U_c * sizeof(u32))
            if par_m_off < 0:
                memcpy(sc.par_map + cm_off, sc.root_to_child, <size_t>U_root * sizeof(u32))
            else:
                par_map = sc.par_map + par_m_off
                for u in range(U_root):
                    sc.par_map[cm_off + u] = sc.root_to_child[par_map[u]]
            sc.par_X_n += U_c * Q
            sc.par_w_n += U_c
            sc.par_map_n += U_root
            pushed = True
            out_pushed[0] = True
            out_cx_off[0] = cx_off
            out_cw_off[0] = cw_off
            out_cm_off[0] = cm_off
            out_U_c[0] = U_c

        for m in range(H_miss):
            if Q_root == 1:
                mword = (sc.miss_M[m] >> r_shift) & tail
                if mword:
                    sc.miss_to_child[m] = EMPTY
                    lost += <u64>B - hapla_popcount(mword)
                    continue
            else:
                mc = maskCount(sc.miss_M + m * Q_root, Q_root, r_start, r_shift, tail, Q)
                if mc:
                    sc.miss_to_child[m] = EMPTY
                    lost += <u64>(B - mc)
                    continue
            if first < 0 or sc.miss_idx[m] < first:
                first = sc.miss_idx[m]
            H_obs += 1
            if Q == 1:
                word = (
                    (sc.miss_X[m] >> r_shift) & tail
                    if Q_root == 1
                    else sliceOneWord(sc.miss_X + m * Q_root, Q_root, r_start, r_shift, tail)
                )
                if direct:
                    sc.miss_to_child[m] = insertDirect(sc, slots, word, 1, &U)
                else:
                    cu = insertQ1(sc, word, 1, &U, &ht_cap, &ht_shift)
                    if cu < 0:
                        return -1
                    sc.miss_to_child[m] = <u32>cu
            else:
                sliceWords(sc.miss_X + m * Q_root, Q_root, r_start, r_shift, tail, Q, tmp_w)
                cu = insertMulti(sc, tmp_w, Q, 1, &U, &ht_cap, &ht_shift)
                if cu < 0:
                    return -1
                sc.miss_to_child[m] = <u32>cu

    if 0 < H_obs and <u64>H_obs < min_mac:
        return 0

    if H_obs == 0:
        cost = codeLengthFromCounts(B, 0, 0, lost, NULL, NULL, NULL)
        if sc.ensureArena(1, 0, 0, 0) < 0:
            return -1
        node = &sc.an_nodes[sc.an_n]
        sc.an_n += 1
        node.cost = cost
        node.lost = lost
        node.beg = beg
        node.end = end
        node.H_obs = 0
        node.u8_off = sc.an_u8_n
        node.u32_off = sc.an_u32_n
        node.u64_off = sc.an_u64_n
        node.K = 0
        node.mode = 0
        node.capped = False
        node.exact = False
        out_cost[0] = cost
        out_lost[0] = lost
        return 1

    freq_min = <u64>ceil(<double>H_obs * min_freq)
    n_min = <u32>(min_mac if min_mac >= freq_min else freq_min)
    d_lim = <u32>max(<u64>1, <u64>ceil(alpha * <double>B))
    if sc.ensureBQ(B, Q, K_max) < 0:
        return -1
    status = clusterUnique(
        sc, U, B, Q, H_obs, g_ptr + beg * H + first, H, d_lim, n_min, K_max, n_iter,
        out_kept, out_n, &K, &mode, &capped, &exact,
    )
    if status == 1:
        return -2
    if status == 2:
        return -3

    cost = codeLengthFromCluster(sc, B, Q, K, mode, <u64>H_obs, lost, out_kept, out_n)
    need_u8 = U_root + H_miss
    need_u32 = K + (<Py_ssize_t>K * B if mode == 2 else 0)
    need_u64 = (<Py_ssize_t>K * Q) + (Q if mode == 2 else 0)
    if sc.ensureArena(1, need_u8, need_u32, need_u64) < 0:
        return -1

    u8_off = sc.an_u8_n
    u32_off = sc.an_u32_n
    u64_off = sc.an_u64_n
    dst_u8 = sc.an_u8 + u8_off
    dst_u32 = sc.an_u32 + u32_off
    dst_u64 = sc.an_u64 + u64_off
    if is_root:
        if U_root > 0:
            memcpy(dst_u8, sc.u_to_label, <size_t>U_root)
        if H_miss > 0:
            memset(dst_u8 + U_root, 255, <size_t>H_miss)
    else:
        if pushed:
            par_map = sc.par_map + cm_off
            for u in range(U_root):
                dst_u8[u] = sc.u_to_label[par_map[u]]
        elif par_m_off < 0:
            for u in range(U_root):
                dst_u8[u] = sc.u_to_label[sc.root_to_child[u]]
        else:
            par_map = sc.par_map + par_m_off
            for u in range(U_root):
                dst_u8[u] = sc.u_to_label[sc.root_to_child[par_map[u]]]
        for m in range(H_miss):
            cu = sc.miss_to_child[m]
            dst_u8[U_root + m] = 255 if cu == EMPTY else sc.u_to_label[cu]

    for i in range(K):
        dst_u32[i] = <u32>out_n[i]
    if mode == 0:
        memcpy(dst_u64, sc.X, <size_t>Q * sizeof(u64))
    elif mode == 1:
        for i in range(K):
            k = out_kept[i]
            for q in range(Q):
                dst_u64[i * Q + q] = sc.X[<Py_ssize_t>k * Q + q] ^ sc.flip[q]
    else:
        memcpy(dst_u64, sc.flip, <size_t>Q * sizeof(u64))
        for i in range(K):
            k = out_kept[i]
            for q in range(Q):
                dst_u64[Q + i * Q + q] = sc.R[<Py_ssize_t>k * Q + q] ^ sc.flip[q]
            memcpy(dst_u32 + K + i * B, sc.C + <Py_ssize_t>k * B, <size_t>B * sizeof(u32))

    node = &sc.an_nodes[sc.an_n]
    sc.an_n += 1
    sc.an_u8_n += need_u8
    sc.an_u32_n += need_u32
    sc.an_u64_n += need_u64
    node.cost = cost
    node.lost = lost
    node.beg = beg
    node.end = end
    node.H_obs = H_obs
    node.u8_off = u8_off
    node.u32_off = u32_off
    node.u64_off = u64_off
    node.K = K
    node.mode = mode
    node.capped = capped
    node.exact = exact
    out_cost[0] = cost
    out_lost[0] = lost
    out_stop_early[0] = (H_obs == H and exact and K == 1)
    return 1


### Recursively select the minimum-MDL binary partition purely nogil with branch-and-bound
cdef int solveAdaptiveNogil(
    ClusterScratch sc,
    const u8* g_ptr,
    Py_ssize_t B_root,
    Py_ssize_t H,
    Py_ssize_t Q_root,
    Py_ssize_t U_root,
    Py_ssize_t H_miss,
    Py_ssize_t first_complete,
    Py_ssize_t beg,
    Py_ssize_t end,
    Py_ssize_t par_x_off,
    Py_ssize_t par_w_off,
    Py_ssize_t par_m_off,
    Py_ssize_t par_beg,
    Py_ssize_t par_Q,
    Py_ssize_t U_par,
    Py_ssize_t minimum,
    double alpha,
    double min_freq,
    u64 min_mac,
    int K_max,
    int n_iter,
    double budget,
    double* out_cost,
    u64* out_lost,
    Py_ssize_t* fits,
) noexcept nogil:
    cdef:
        Py_ssize_t B = end - beg, Q = (B + 63) >> 6, mid
        Py_ssize_t mark_n = sc.an_n, mark_u8 = sc.an_u8_n
        Py_ssize_t mark_u32 = sc.an_u32_n, mark_u64 = sc.an_u64_n
        Py_ssize_t mark_px = sc.par_X_n, mark_pw = sc.par_w_n, mark_pm = sc.par_map_n
        Py_ssize_t child_n, child_u8, child_u32, child_u64
        Py_ssize_t cnt_n, cnt_u8, cnt_u32, cnt_u64, du8, du32, du64, i
        Py_ssize_t cx_off = par_x_off, cw_off = par_w_off, cm_off = par_m_off
        Py_ssize_t c_beg = par_beg, c_Q = par_Q, c_U = U_par
        int p_ok, l_ok, r_ok
        double p_cost = 0.0, lc = 0.0, rc = 0.0, cur_budget, lb_l, lb_r, tol
        u64 p_lost = 0, ll = 0, rl = 0
        bint stop_early = False, pushed = False, can_split = ((B >> 1) >= minimum)

    tol = 1e-9 * (1.0 + budget) if budget < 1e200 else 1e-9
    if budget < 1e200 and adaptiveLowerBound(B, H_miss) > budget + tol:
        return 0

    p_ok = fitAdaptiveNode(
        sc, g_ptr, B_root, H, Q_root, U_root, H_miss, first_complete, beg, end,
        par_x_off, par_w_off, par_m_off, par_beg, par_Q, U_par, can_split,
        alpha, min_freq, min_mac, K_max, n_iter, &p_cost, &p_lost, &stop_early,
        &pushed, &cx_off, &cw_off, &cm_off, &c_U,
    )
    if p_ok < 0:
        sc.par_X_n = mark_px
        sc.par_w_n = mark_pw
        sc.par_map_n = mark_pm
        return p_ok
    if pushed:
        c_beg = beg
        c_Q = Q
    if p_ok == 1:
        fits[0] += 1
        if stop_early:
            sc.par_X_n = mark_px
            sc.par_w_n = mark_pw
            sc.par_map_n = mark_pm
            if budget >= 1e200 or p_cost <= budget + tol:
                out_cost[0] = p_cost
                out_lost[0] = p_lost
                return 1
            sc.an_n = mark_n
            sc.an_u8_n = mark_u8
            sc.an_u32_n = mark_u32
            sc.an_u64_n = mark_u64
            return 0

    child_n = sc.an_n
    child_u8 = sc.an_u8_n
    child_u32 = sc.an_u32_n
    child_u64 = sc.an_u64_n
    cur_budget = p_cost if (p_ok == 1 and p_cost < budget) else budget
    tol = 1e-9 * (1.0 + cur_budget) if cur_budget < 1e200 else 1e-9

    if can_split:
        mid = beg + (B >> 1)
        lb_l = adaptiveLowerBound(mid - beg, H_miss)
        lb_r = adaptiveLowerBound(end - mid, H_miss)
        if cur_budget >= 1e200 or lb_l + lb_r <= cur_budget + tol:
            l_ok = solveAdaptiveNogil(
                sc, g_ptr, B_root, H, Q_root, U_root, H_miss, first_complete, beg, mid,
                cx_off, cw_off, cm_off, c_beg, c_Q, c_U,
                minimum, alpha, min_freq, min_mac, K_max, n_iter,
                cur_budget - lb_r if cur_budget < 1e200 else 1e300, &lc, &ll, fits,
            )
            if l_ok < 0:
                sc.par_X_n = mark_px
                sc.par_w_n = mark_pw
                sc.par_map_n = mark_pm
                return l_ok
            if l_ok == 1 and (cur_budget >= 1e200 or lc + lb_r <= cur_budget + tol):
                r_ok = solveAdaptiveNogil(
                    sc, g_ptr, B_root, H, Q_root, U_root, H_miss, first_complete, mid, end,
                    cx_off, cw_off, cm_off, c_beg, c_Q, c_U,
                    minimum, alpha, min_freq, min_mac, K_max, n_iter,
                    cur_budget - lc if cur_budget < 1e200 else 1e300, &rc, &rl, fits,
                )
                if r_ok < 0:
                    sc.par_X_n = mark_px
                    sc.par_w_n = mark_pw
                    sc.par_map_n = mark_pm
                    return r_ok
                if r_ok == 1 and (
                    p_ok == 0 or p_cost > lc + rc or (p_cost == lc + rc and p_lost > ll + rl)
                ):
                    if child_n > mark_n:
                        cnt_n = sc.an_n - child_n
                        cnt_u8 = sc.an_u8_n - child_u8
                        cnt_u32 = sc.an_u32_n - child_u32
                        cnt_u64 = sc.an_u64_n - child_u64
                        du8 = child_u8 - mark_u8
                        du32 = child_u32 - mark_u32
                        du64 = child_u64 - mark_u64
                        memmove(
                            sc.an_nodes + mark_n, sc.an_nodes + child_n,
                            <size_t>cnt_n * sizeof(AdaptiveNode),
                        )
                        if cnt_u8 > 0 and du8 > 0:
                            memmove(sc.an_u8 + mark_u8, sc.an_u8 + child_u8, <size_t>cnt_u8)
                        if cnt_u32 > 0 and du32 > 0:
                            memmove(
                                sc.an_u32 + mark_u32, sc.an_u32 + child_u32,
                                <size_t>cnt_u32 * sizeof(u32),
                            )
                        if cnt_u64 > 0 and du64 > 0:
                            memmove(
                                sc.an_u64 + mark_u64, sc.an_u64 + child_u64,
                                <size_t>cnt_u64 * sizeof(u64),
                            )
                        for i in range(mark_n, mark_n + cnt_n):
                            sc.an_nodes[i].u8_off -= du8
                            sc.an_nodes[i].u32_off -= du32
                            sc.an_nodes[i].u64_off -= du64
                        sc.an_n = mark_n + cnt_n
                        sc.an_u8_n = mark_u8 + cnt_u8
                        sc.an_u32_n = mark_u32 + cnt_u32
                        sc.an_u64_n = mark_u64 + cnt_u64
                    sc.par_X_n = mark_px
                    sc.par_w_n = mark_pw
                    sc.par_map_n = mark_pm
                    out_cost[0] = lc + rc
                    out_lost[0] = ll + rl
                    return 1
            sc.an_n = child_n
            sc.an_u8_n = child_u8
            sc.an_u32_n = child_u32
            sc.an_u64_n = child_u64

    sc.par_X_n = mark_px
    sc.par_w_n = mark_pw
    sc.par_map_n = mark_pm
    if p_ok == 1 and (budget >= 1e200 or p_cost <= budget + (1e-9 * (1.0 + budget))):
        out_cost[0] = p_cost
        out_lost[0] = p_lost
        return 1
    sc.an_n = mark_n
    sc.an_u8_n = mark_u8
    sc.an_u32_n = mark_u32
    sc.an_u64_n = mark_u64
    return 0


### Expand one winning adaptive arena node into caller label, median, count, and size buffers
cdef inline void exportAdaptiveNode(
    ClusterScratch sc,
    const AdaptiveNode* node,
    Py_ssize_t H,
    Py_ssize_t U_root,
    Py_ssize_t H_miss,
    u8* labels_ptr,
    u8* R_out,
    u64* C_out,
    u64* n_out,
) noexcept nogil:
    cdef:
        Py_ssize_t h, m, B = node.end - node.beg, Q = (B + 63) >> 6, i, q, base, stop, j
        int K = node.K, mode = node.mode
        u32 inv, val
        u64 ni, word, fw
        const u8* r_ptr
        const u8* m_ptr
        const u32* src_u32
        const u32* src_C
        const u64* src_u64
        const u64* src_R
    if node.H_obs == 0:
        memset(labels_ptr, 255, <size_t>H)
        return
    if node.H_obs == H and K == 1:
        memset(labels_ptr, 0, <size_t>H)
    else:
        r_ptr = sc.an_u8 + node.u8_off
        m_ptr = r_ptr + U_root
        if H_miss == 0:
            for h in range(H):
                labels_ptr[h] = r_ptr[sc.root_inv[h]]
        else:
            for h in range(H):
                inv = sc.root_inv[h]
                if inv != EMPTY:
                    labels_ptr[h] = r_ptr[inv]
            for m in range(H_miss):
                labels_ptr[sc.miss_idx[m]] = m_ptr[m]
    if K == 0:
        return
    src_u32 = sc.an_u32 + node.u32_off
    src_u64 = sc.an_u64 + node.u64_off
    for i in range(K):
        n_out[i] = <u64>src_u32[i]
    if mode < 2:
        for i in range(K):
            ni = n_out[i]
            for q in range(Q):
                base = q << 6
                stop = min(B, base + 64)
                word = src_u64[i * Q + q]
                for j in range(base, stop):
                    val = <u32>((word >> (j - base)) & 1)
                    R_out[i * B + j] = <u8>val
                    C_out[i * B + j] = ni if val else 0
    else:
        src_R = src_u64 + Q
        src_C = src_u32 + K
        for i in range(K):
            ni = n_out[i]
            for q in range(Q):
                base = q << 6
                stop = min(B, base + 64)
                word = src_R[i * Q + q]
                fw = src_u64[q]
                for j in range(base, stop):
                    R_out[i * B + j] = <u8>((word >> (j - base)) & 1)
                    if (fw >> (j - base)) & 1:
                        C_out[i * B + j] = ni - <u64>src_C[i * B + j]
                    else:
                        C_out[i * B + j] = <u64>src_C[i * B + j]


### Select optimal adaptive partition purely nogil with deferred label and median unpacking
def adaptiveCluster(
    meta,
    const u8[:, ::1] G,
    bint missing,
    pos,
    Py_ssize_t minimum,
    double alpha = 0,
    double min_freq = 0.001,
    min_mac=5,
    int K_max = 255,
    n_iter=1000,
    ClusterScratch scratch = None,
):
    cdef:
        Py_ssize_t B_root = G.shape[0], H = G.shape[1], Q_root = (B_root + 63) >> 6
        Py_ssize_t U_root = 0, H_miss = 0, first_c = -1, fits = 0, idx, B
        int build_status = 0, solve_status = 0, max_iter, K
        u64 min_mac_u, total_lost = 0
        double total_cost = 0.0
        ClusterScratch sc = ClusterScratch() if scratch is None else scratch
        const u8* g_ptr = &G[0, 0] if B_root > 0 and H > 0 else NULL
        AdaptiveNode* node
        u8[::1] labels
        u8[:, ::1] R_out
        u64[:, ::1] C_out
        u64[::1] n_out

    validateClusterParams(B_root, H, alpha, min_freq, min_mac, K_max, n_iter)
    max_iter = int(n_iter)
    if minimum < 1 or len(pos) != B_root:
        raise ValueError("Adaptive bounds require positive minimum and matching variant positions")
    min_mac_u = <u64>(H + 1) if min_mac > H else <u64>int(min_mac)

    with nogil:
        sc.an_n = 0
        sc.an_u8_n = 0
        sc.an_u32_n = 0
        sc.an_u64_n = 0
        sc.par_X_n = 0
        sc.par_w_n = 0
        sc.par_map_n = 0
        build_status = buildAdaptiveRoot(
            sc, g_ptr, B_root, H, Q_root, missing, &U_root, &H_miss, &first_c
        )
        if build_status == 0:
            solve_status = solveAdaptiveNogil(
                sc, g_ptr, B_root, H, Q_root, U_root, H_miss, first_c, 0, B_root,
                -1, -1, -1, 0, Q_root, U_root,
                minimum, alpha, min_freq, min_mac_u, K_max, max_iter, 1e300,
                &total_cost, &total_lost, &fits,
            )

    if build_status == -1 or solve_status == -1:
        raise MemoryError("Cannot allocate adaptive workspace")
    if build_status == -2:
        raise ValueError(
            "Expected binary GT (or 255 for missing). Complete-data flag must be valid"
        )
    if solve_status == -2:
        raise RuntimeError(f"Growth did not converge within {n_iter} iterations")
    if solve_status == -3:
        raise RuntimeError(f"Pruning did not converge within {n_iter} iterations")
    if solve_status == 0:
        raise ValueError("Minimum cluster count exceeds the observed haplotypes in this window")

    results = []
    for idx in range(sc.an_n):
        node = &sc.an_nodes[idx]
        B = node.end - node.beg
        K = node.K
        labels = np.empty(H, dtype=np.uint8)
        R_out = np.empty((K, B), dtype=np.uint8)
        C_out = np.empty((K, B), dtype=np.uint64)
        n_out = np.empty(K, dtype=np.uint64)
        with nogil:
            exportAdaptiveNode(
                sc, node, H, U_root, H_miss, &labels[0],
                &R_out[0, 0] if K > 0 else NULL,
                &C_out[0, 0] if K > 0 else NULL,
                &n_out[0] if K > 0 else NULL,
            )
        results.append(
            dict(
                labels=np.asarray(labels),
                medians=np.asarray(R_out),
                counts=np.asarray(C_out),
                sizes=np.asarray(n_out),
                stats=dict(
                    missing=H - node.H_obs,
                    K=K,
                    capped=bool(node.capped),
                    exact=bool(node.exact),
                ),
                window=(
                    meta[0] + node.beg,
                    meta[1],
                    int(pos[node.beg]),
                    int(pos[node.end - 1]),
                    B,
                ),
            )
        )
    return total_cost, int(total_lost), results, int(fits)


##### Soft Likelihoods, PLINK Export, and Prediction


### Core nogil likelihood calculation: popcount monomorphic sites, SIMD polymorphic sites
cdef int likelihoodsCore(
    const u8* R,
    const u64* C,
    const u64* n,
    Py_ssize_t K,
    Py_ssize_t B,
    float* out,
    double* acc,
    u64* R_bits,
    u64* maj_bits,
    u64* mono_mask,
    u32* poly_j,
    double* poly_o,
    double* poly_z,
    u8** rt_ptr,
    Py_ssize_t* rt_cap,
    bint rt_stack_fixed,
) noexcept nogil:
    cdef:
        Py_ssize_t Q = (B + 63) >> 6, a, b, j, q, j0, j1, n_mono, n_poly, pi
        u64 nb, half, c_val, minor, mm, mb, bit
        double p, l_min, l_max
        const u64* cb
        u8* rt = rt_ptr[0]
        bint rt_ready = False
    if Q > 0:
        hapla_pack_medians(R, K, B, Q, R_bits)
    for b in range(K):
        nb = n[b]
        half = nb >> 1
        cb = C + b * B
        n_mono = 0
        n_poly = 0
        for q in range(Q):
            j0 = q << 6
            j1 = B if B < j0 + 64 else j0 + 64
            mm = 0
            mb = 0
            for j in range(j0, j1):
                c_val = cb[j]
                minor = c_val if c_val <= nb - c_val else nb - c_val
                if minor == 0 or (<double>minor / <double>nb) <= 1e-5:
                    bit = <u64>1 << (j - j0)
                    mm |= bit
                    if c_val > half:
                        mb |= bit
                    n_mono += 1
                else:
                    p = <double>minor / <double>nb
                    l_min = log(p)
                    l_max = log(1.0 - p)
                    poly_j[n_poly] = <u32>j
                    if c_val > half:
                        poly_o[n_poly] = l_max
                        poly_z[n_poly] = l_min
                    else:
                        poly_o[n_poly] = l_min
                        poly_z[n_poly] = l_max
                    n_poly += 1
            mono_mask[q] = mm
            maj_bits[q] = mb
        if n_mono > 0:
            hapla_lik_mono_init(acc, R_bits, maj_bits, mono_mask, K, Q, n_mono, LOG_1E5, LOG_1M1E5)
        else:
            memset(acc, 0, <size_t>K * sizeof(double))
        if n_poly > 0:
            if not rt_ready:
                if not rt_stack_fixed:
                    if _grow(<void**>rt_ptr, rt_cap, K * B, sizeof(u8)) < 0:
                        return -1
                    rt = rt_ptr[0]
                for a in range(K):
                    for j in range(B):
                        rt[j * K + a] = R[a * B + j]
                rt_ready = True
            for pi in range(n_poly):
                hapla_lik_accum(acc, rt + <Py_ssize_t>poly_j[pi] * K, K, poly_o[pi], poly_z[pi])
        for a in range(K):
            out[a * K + b] = <float>acc[a]
    return 0


### Internal nogil likelihood helper reusing ClusterScratch buffers (K <= 255)
cdef inline int likelihoodsInto(
    ClusterScratch sc,
    const u8* R,
    const u64* C,
    const u64* n,
    Py_ssize_t K,
    Py_ssize_t B,
    float* out,
) noexcept nogil:
    cdef:
        Py_ssize_t Q = (B + 63) >> 6
        double[256] acc_stack
    if K == 0:
        return 0
    if sc.ensureLik(K, B, Q) < 0:
        return -1
    return likelihoodsCore(
        R, C, n, K, B, out, acc_stack,
        sc.lik_rb, sc.lik_rb + K * Q, sc.lik_rb + (K + 1) * Q,
        sc.lik_pj, sc.lik_po, sc.lik_pz,
        &sc.lik_rt, &sc.cap_lik_rt, False,
    )


### Score medians under clipped within-cluster allele frequencies (exact flip-invariant sum)
def likelihoods(const u8[:, ::1] R, const u64[:, ::1] C, const u64[::1] n):
    cdef:
        Py_ssize_t K = R.shape[0], B = R.shape[1], Q = (B + 63) >> 6, a, j
        double[256] acc_stack
        u64[1024] rb_stack
        u64[4] maj_stack
        u64[4] mm_stack
        u32[256] pj_stack
        double[256] po_stack
        double[256] pz_stack
        u8[16384] rt_stack
        double* acc = NULL
        u64* rb = NULL
        u64* maj = NULL
        u64* mm = NULL
        u32* pj = NULL
        double* po = NULL
        double* pz = NULL
        u8* rt = NULL
        Py_ssize_t rt_cap = 0
        bint alloc_acc = False, alloc_rb = False, alloc_b = False, rt_fixed = False
        int err = 0, mem_err = 0
    if C.shape[0] != K or C.shape[1] != B or n.shape[0] != K:
        raise ValueError("Median and count dimensions differ")
    cdef float[:, ::1] result = np.empty((K, K), dtype=np.float32)
    if K == 0:
        return np.asarray(result)
    with nogil:
        for a in range(K):
            if n[a] == 0:
                err = 1
                break
            for j in range(B):
                if C[a, j] > n[a] or R[a, j] > 1:
                    err = 2
                    break
            if err:
                break
    if err == 1:
        raise ValueError("Cannot score an empty cluster")
    if err == 2:
        raise ValueError("Invalid median or allele count")
    if K <= 256:
        acc = acc_stack
    else:
        acc = <double*>malloc(<size_t>K * sizeof(double))
        if acc == NULL:
            raise MemoryError("Cannot allocate likelihood accumulator")
        alloc_acc = True
    try:
        if Q <= 4 and K * Q <= 1024:
            rb = rb_stack
            maj = maj_stack
            mm = mm_stack
        else:
            rb = <u64*>malloc(<size_t>(K + 2) * <size_t>max(<Py_ssize_t>1, Q) * sizeof(u64))
            if rb == NULL:
                raise MemoryError("Cannot allocate packed medians")
            maj = rb + K * Q
            mm = maj + Q
            alloc_rb = True
        if B <= 256:
            pj = pj_stack
            po = po_stack
            pz = pz_stack
        else:
            pj = <u32*>malloc(<size_t>B * sizeof(u32))
            po = <double*>malloc(<size_t>B * sizeof(double))
            pz = <double*>malloc(<size_t>B * sizeof(double))
            if pj == NULL or po == NULL or pz == NULL:
                free(pj)
                free(po)
                free(pz)
                pj = NULL
                po = NULL
                pz = NULL
                raise MemoryError("Cannot allocate site workspace")
            alloc_b = True
        if K * B <= 16384:
            rt = rt_stack
            rt_fixed = True
        with nogil:
            mem_err = likelihoodsCore(
                &R[0, 0] if B > 0 else NULL,
                &C[0, 0] if B > 0 else NULL,
                &n[0],
                K,
                B,
                &result[0, 0],
                acc,
                rb,
                maj,
                mm,
                pj,
                po,
                pz,
                &rt,
                &rt_cap,
                rt_fixed,
            )
        if mem_err:
            raise MemoryError("Cannot allocate transposed medians")
    finally:
        if alloc_acc:
            free(acc)
        if alloc_rb:
            free(rb)
        if alloc_b:
            free(pj)
            free(po)
            free(pz)
        if not rt_fixed and rt != NULL:
            free(rt)
    return np.asarray(result)


### Encode diploid cluster dosages into a caller-provided SNP-major PLINK buffer
cdef void plinkEncode(
    const u8* lbl_ptr,
    Py_ssize_t N,
    int K,
    Py_ssize_t row_bytes,
    bint any_miss,
    u8* res_ptr,
) noexcept nogil:
    cdef:
        Py_ssize_t i, k, bi, b0, tb, tile_b, i0, i1
        u8 a, b, eq, code, byte_val, tail
        int sh, rem
        u8[32768] tile

    if K > 16 and row_bytes > 512:
        tile_b = 32768 // K
        if tile_b > row_bytes:
            tile_b = row_bytes
        rem = <int>(N & 3)
        tail = <u8>((1u << (2 * rem)) - 1u) if rem else 0xFF
        b0 = 0
        while b0 < row_bytes:
            tb = tile_b if b0 + tile_b <= row_bytes else (row_bytes - b0)
            i0 = b0 << 2
            i1 = (b0 + tb) << 2
            if i1 > N:
                i1 = N
            if not any_miss:
                memset(tile, 0xFF, <size_t>K * <size_t>tb)
                if b0 + tb == row_bytes and rem:
                    for k in range(K):
                        tile[(k + 1) * tb - 1] = tail
                for i in range(i0, i1):
                    a = lbl_ptr[2 * i]
                    b = lbl_ptr[2 * i + 1]
                    bi = (i >> 2) - b0
                    sh = <int>((i & 3) << 1)
                    eq = <u8>(a == b)
                    tile[<Py_ssize_t>a * tb + bi] ^= <u8>((1u + (eq << 1)) << sh)
                    tile[<Py_ssize_t>b * tb + bi] ^= <u8>((1u - eq) << sh)
            else:
                i = i0
                bi = 0
                while i + 4 <= i1:
                    byte_val = 1 if (lbl_ptr[2 * i] == 255 or lbl_ptr[2 * i + 1] == 255) else 3
                    byte_val |= (1 if (lbl_ptr[2 * i + 2] == 255 or lbl_ptr[2 * i + 3] == 255) else 3) << 2
                    byte_val |= (1 if (lbl_ptr[2 * i + 4] == 255 or lbl_ptr[2 * i + 5] == 255) else 3) << 4
                    byte_val |= (1 if (lbl_ptr[2 * i + 6] == 255 or lbl_ptr[2 * i + 7] == 255) else 3) << 6
                    tile[bi] = byte_val
                    i += 4
                    bi += 1
                if i < i1:
                    byte_val = 0
                    sh = 0
                    while i < i1:
                        code = 1 if (lbl_ptr[2 * i] == 255 or lbl_ptr[2 * i + 1] == 255) else 3
                        byte_val |= code << sh
                        sh += 2
                        i += 1
                    tile[bi] = byte_val
                for k in range(1, K):
                    memcpy(tile + k * tb, tile, <size_t>tb)
                for i in range(i0, i1):
                    a = lbl_ptr[2 * i]
                    b = lbl_ptr[2 * i + 1]
                    if a != 255 and b != 255:
                        bi = (i >> 2) - b0
                        sh = <int>((i & 3) << 1)
                        eq = <u8>(a == b)
                        tile[<Py_ssize_t>a * tb + bi] ^= <u8>((1u + (eq << 1)) << sh)
                        tile[<Py_ssize_t>b * tb + bi] ^= <u8>((1u - eq) << sh)
            for k in range(K):
                memcpy(res_ptr + k * row_bytes + b0, tile + k * tb, <size_t>tb)
            b0 += tb
        return

    if not any_miss:
        memset(res_ptr, 0xFF, <size_t>K * <size_t>row_bytes)
        rem = <int>(N & 3)
        if rem:
            tail = <u8>((1u << (2 * rem)) - 1u)
            for k in range(K):
                res_ptr[(k + 1) * row_bytes - 1] = tail
        for i in range(N):
            a = lbl_ptr[2 * i]
            b = lbl_ptr[2 * i + 1]
            bi = i >> 2
            sh = <int>((i & 3) << 1)
            eq = <u8>(a == b)
            res_ptr[<Py_ssize_t>a * row_bytes + bi] ^= <u8>((1u + (eq << 1)) << sh)
            res_ptr[<Py_ssize_t>b * row_bytes + bi] ^= <u8>((1u - eq) << sh)
        return

    i = 0
    bi = 0
    while i + 4 <= N:
        byte_val = 1 if (lbl_ptr[2 * i] == 255 or lbl_ptr[2 * i + 1] == 255) else 3
        byte_val |= (1 if (lbl_ptr[2 * i + 2] == 255 or lbl_ptr[2 * i + 3] == 255) else 3) << 2
        byte_val |= (1 if (lbl_ptr[2 * i + 4] == 255 or lbl_ptr[2 * i + 5] == 255) else 3) << 4
        byte_val |= (1 if (lbl_ptr[2 * i + 6] == 255 or lbl_ptr[2 * i + 7] == 255) else 3) << 6
        res_ptr[bi] = byte_val
        i += 4
        bi += 1
    if i < N:
        byte_val = 0
        sh = 0
        while i < N:
            code = 1 if (lbl_ptr[2 * i] == 255 or lbl_ptr[2 * i + 1] == 255) else 3
            byte_val |= code << sh
            sh += 2
            i += 1
        res_ptr[bi] = byte_val
    for k in range(1, K):
        memcpy(res_ptr + k * row_bytes, res_ptr, <size_t>row_bytes)
    for i in range(N):
        a = lbl_ptr[2 * i]
        b = lbl_ptr[2 * i + 1]
        if a != 255 and b != 255:
            bi = i >> 2
            sh = <int>((i & 3) << 1)
            eq = <u8>(a == b)
            res_ptr[<Py_ssize_t>a * row_bytes + bi] ^= <u8>((1u + (eq << 1)) << sh)
            res_ptr[<Py_ssize_t>b * row_bytes + bi] ^= <u8>((1u - eq) << sh)


### Encode diploid cluster dosages as SNP-major PLINK rows in O(N + K*N/4)
def plinkWindow(const u8[::1] labels, int K, bint missing = True):
    cdef Py_ssize_t H = labels.shape[0]
    if H % 2 or not 0 <= K <= 255:
        raise ValueError("PLINK output requires diploid samples and 0..255 clusters")
    result = np.empty((K, ((H >> 1) + 3) >> 2), dtype=np.uint8)
    plinkWindowInto(labels, K, result, missing)
    return result


### Encode diploid cluster dosages into a preallocated output slice
def plinkWindowInto(const u8[::1] labels, int K, u8[:, ::1] out, bint missing = True):
    cdef:
        Py_ssize_t H = labels.shape[0], N = H >> 1, row_bytes = (N + 3) >> 2, i
        bint any_miss = False, bad = False
        u8 v
    if H % 2 or not 0 <= K <= 255 or out.shape[0] != K or out.shape[1] != row_bytes:
        raise ValueError("PLINK output requires diploid samples and matching output buffer")
    with nogil:
        if missing:
            for i in range(H):
                v = labels[i]
                if v == 255:
                    any_miss = True
                elif v >= K:
                    bad = True
                    break
        else:
            for i in range(H):
                if labels[i] >= K:
                    bad = True
                    break
        if not bad and K > 0 and row_bytes > 0:
            plinkEncode(&labels[0], N, K, row_bytes, any_miss, &out[0, 0])
    if bad:
        raise ValueError("Invalid haplotype cluster assignment")


### Update cumulative fit_key digest for one fitted window without copying R, C, or n
cdef inline void hashWindowFit(
    bytearray fit_key,
    int64_t idx,
    const u8* R_ptr,
    const u64* C_ptr,
    const u64* n_ptr,
    int K,
    Py_ssize_t B,
):
    cdef Py_ssize_t kb = <Py_ssize_t>K * B
    h = sha256()
    if K > 0:
        if kb > 0:
            with PyMemoryView_FromMemory(<char*>R_ptr, kb, PyBUF_READ) as mv_r:
                h.update(mv_r)
            with PyMemoryView_FromMemory(
                <char*>C_ptr, kb * <Py_ssize_t>sizeof(u64), PyBUF_READ
            ) as mv_c:
                h.update(
                    mv_c
                    if _LITTLE
                    else np.frombuffer(mv_c, dtype=np.uint64).astype("<u8", copy=False)
                )
        with PyMemoryView_FromMemory(
            <char*>n_ptr, <Py_ssize_t>K * <Py_ssize_t>sizeof(u64), PyBUF_READ
        ) as mv_n:
            h.update(
                mv_n
                if _LITTLE
                else np.frombuffer(mv_n, dtype=np.uint64).astype("<u8", copy=False)
            )
    fit_key.extend(int(idx).to_bytes(8, "little"))
    fit_key.extend(h.digest())


### Raise formatted window-scoped batch error matching cluster.py contract
cdef void raiseBatchError(int err_code, object meta, object n_iter):
    _, chrom, beg, end, _ = meta
    pfx = f"{chrom}:{beg}-{end}: "
    if err_code == -1:
        raise MemoryError(f"{pfx}Cannot allocate clustering workspace")
    if err_code == -2:
        raise ValueError(
            f"{pfx}Expected binary GT (or 255 for missing). Complete-data flag must be valid"
        )
    if err_code == -3:
        raise ValueError(
            f"{pfx}Minimum cluster count exceeds the observed haplotypes in this window"
        )
    if err_code == -4:
        raise ValueError(f"{pfx}Missing GT encountered with --missing error")
    if err_code == 1:
        raise RuntimeError(f"{pfx}Growth did not converge within {n_iter} iterations")
    if err_code == 2:
        raise RuntimeError(f"{pfx}Pruning did not converge within {n_iter} iterations")
    raise RuntimeError(f"{pfx}Unexpected clustering error")


### Fit an entire batch of fixed/physical/predefined windows in one nogil call
def fitBatchInto(
    const u8[:, ::1] block,
    list specs,
    list flags,
    u8[:, ::1] z_buf,
    double alpha = 0,
    double min_freq = 0.001,
    min_mac=5,
    int K_max = 255,
    n_iter=1000,
    bint err_on_miss = False,
    bint do_medians = False,
    bint do_plink = False,
    ClusterScratch scratch = None,
):
    cdef:
        Py_ssize_t W_b = len(specs), M = block.shape[0], H = block.shape[1], N = H >> 1
        Py_ssize_t row_bytes = (N + 3) >> 2, i, s0, s1, B, Q, H_obs = 0
        Py_ssize_t tot_r = 0, tot_n = 0, tot_blk = 0, tot_bed = 0, kb, kk, k_bed
        Py_ssize_t n_clus = 0, n_miss = 0, n_all_miss = 0, n_cap = 0, n_exact = 0
        int K = 0, mode = 0, status = 0, err_code = 0, max_iter
        Py_ssize_t err_idx = -1
        u64 min_mac_u
        u8[256] out_kept
        u64[256] out_n
        bint capped = False, exact = False, miss_f
        const u8* blk_ptr = &block[0, 0] if M > 0 and H > 0 else NULL
        u8* z_base = &z_buf[0, 0] if W_b > 0 and H > 0 else NULL
        ClusterScratch sc = ClusterScratch() if scratch is None else scratch
        BatchJobSpec* job
        BatchWinInfo* wi
        u8* r_dst
        u64* c_dst
        u64* n_dst

    if z_buf.shape[0] < W_b or z_buf.shape[1] != H:
        raise ValueError("Output label buffer dimensions differ from batch")
    if do_plink and (H & 1):
        raise ValueError("PLINK output requires diploid samples and 0..255 clusters")
    if W_b == 0:
        return (
            (0, 0, 0, 0, 0, 0, 0, 1 << 30, 0),
            b"",
            bytearray(),
            b"" if do_medians else None,
            b"" if do_medians else None,
            b"" if do_medians else None,
            b"" if do_plink else None,
            [] if do_plink else None,
        )
    validateClusterParams(1, H, alpha, min_freq, min_mac, K_max, n_iter)
    max_iter = int(n_iter)
    min_mac_u = <u64>(H + 1) if min_mac > H else <u64>int(min_mac)
    if _grow(<void**>&sc.bat_jobs, &sc.cap_bat_jobs, W_b, sizeof(BatchJobSpec)) < 0:
        raise MemoryError("Cannot allocate batch job array")
    if sc.ensureBat(W_b, 0, 0, 0, 0, 0) < 0:
        raise MemoryError("Cannot allocate batch metadata array")
    if flags is not None and len(flags) != W_b:
        raise ValueError("Missing-flag list length differs from batch")
    for i in range(W_b):
        meta, s0, s1 = specs[i]
        B = s1 - s0
        if s0 < 0 or s1 <= s0 or s1 > M or B >= 2**32 - 1:
            raise ValueError("A window must have positive dimensions below uint32 limits")
        if len(meta) != 5 or meta[4] != B:
            raise ValueError("Window metadata width differs from slice dimensions")
        sc.bat_jobs[i].s0 = s0
        sc.bat_jobs[i].s1 = s1
        sc.bat_jobs[i].miss = flags is not None and bool(flags[i])

    with nogil:
        for i in range(W_b):
            job = &sc.bat_jobs[i]
            s0 = job.s0
            s1 = job.s1
            B = s1 - s0
            Q = (B + 63) >> 6
            miss_f = job.miss
            if miss_f and err_on_miss:
                err_code = -4
                err_idx = i
                break
            status = fitCoreNogil(
                sc, blk_ptr + s0 * H, B, H, miss_f, NULL, NULL, 0, 0,
                alpha, min_freq, min_mac_u, K_max, max_iter, z_base + i * H,
                out_kept, out_n, &K, &mode, &H_obs, &capped, &exact,
            )
            if status != 0:
                err_code = status
                err_idx = i
                break
            kb = <Py_ssize_t>K * B
            kk = (<Py_ssize_t>K * K) if (do_medians and K > 0) else 0
            k_bed = (<Py_ssize_t>K * row_bytes) if (do_plink and K > 0) else 0
            if (
                kb > SSIZE_MAX_VAL - tot_r
                or K > SSIZE_MAX_VAL - tot_n
                or kk > SSIZE_MAX_VAL - tot_blk
                or k_bed > SSIZE_MAX_VAL - tot_bed
                or sc.ensureBat(W_b, tot_r + kb, tot_n + K, tot_blk + kk, tot_bed + k_bed, 0) < 0
            ):
                err_code = -1
                err_idx = i
                break
            wi = &sc.bat_win[i]
            wi.block_i = i
            wi.beg = 0
            wi.end = B
            wi.r_off = tot_r
            wi.c_off = tot_r
            wi.n_off = tot_n
            wi.miss = H - H_obs
            wi.K = K
            wi.capped = capped
            wi.exact = exact
            if K > 0:
                r_dst = sc.bat_R + tot_r
                c_dst = sc.bat_C + tot_r
                n_dst = sc.bat_n + tot_n
                exportClusterOutput(sc, B, Q, K, mode, out_kept, out_n, r_dst, c_dst)
                memcpy(n_dst, out_n, <size_t>K * sizeof(u64))
                if do_medians:
                    if likelihoodsInto(sc, r_dst, c_dst, n_dst, K, B, sc.bat_blk + tot_blk) < 0:
                        err_code = -1
                        err_idx = i
                        break
                if do_plink and row_bytes > 0:
                    plinkEncode(
                        z_base + i * H, N, K, row_bytes, (H - H_obs) > 0, sc.bat_bed + tot_bed
                    )
            tot_r += kb
            tot_n += K
            tot_blk += kk
            tot_bed += k_bed

    if err_code != 0:
        raiseBatchError(err_code, specs[err_idx][0], n_iter)

    win_parts = []
    fit_key = bytearray()
    wix_parts = [] if do_medians else None
    bim = [] if do_plink else None
    for i in range(W_b):
        meta = specs[i][0]
        idx, chrom, beg, end, B = meta
        wi = &sc.bat_win[i]
        K = wi.K
        n_clus += K
        n_miss += wi.miss
        if K == 0:
            n_all_miss += 1
        if wi.capped:
            n_cap += 1
        if wi.exact:
            n_exact += 1
        hashWindowFit(
            fit_key, idx,
            sc.bat_R + wi.r_off if K > 0 else NULL,
            sc.bat_C + wi.c_off if K > 0 else NULL,
            sc.bat_n + wi.n_off if K > 0 else NULL,
            K, B,
        )
        win_parts.append(f"{chrom}\t{beg}\t{end}\t{end - beg}\t{B}\t{K}\n")
        if do_medians:
            wix_parts.append(f"{idx}\n")
        if do_plink:
            bim.append((meta, idx, idx + B, K))

    bcm = PyBytes_FromStringAndSize(<const char*>sc.bat_R, tot_r) if do_medians else None
    blk = (
        PyBytes_FromStringAndSize(<const char*>sc.bat_blk, tot_blk * <Py_ssize_t>sizeof(float))
        if do_medians
        else None
    )
    bed = PyBytes_FromStringAndSize(<const char*>sc.bat_bed, tot_bed) if do_plink else None
    counts = (W_b, n_clus, n_miss, n_all_miss, n_cap, n_exact, 0, 1 << 30, 0)
    win = "".join(win_parts).encode()
    wix = "".join(wix_parts).encode() if do_medians else None
    return counts, win, fit_key, bcm, blk, wix, bed, bim


### Fit an entire batch of adaptive search blocks in one nogil call into pooled buffers
def adaptiveBatchInto(
    const u8[:, ::1] block,
    const int64_t[::1] pos,
    list specs,
    list flags,
    Py_ssize_t minimum,
    double alpha = 0,
    double min_freq = 0.001,
    min_mac=5,
    int K_max = 255,
    n_iter=1000,
    bint err_on_miss = False,
    bint do_medians = False,
    bint do_plink = False,
    object z_pool = None,
    ClusterScratch scratch = None,
):
    from hapla.windows import acquireBuffer

    cdef:
        Py_ssize_t W_b = len(specs), M = block.shape[0], H = block.shape[1], N = H >> 1
        Py_ssize_t row_bytes = (N + 3) >> 2, bi, s0, s1, B_root, Q_root
        Py_ssize_t U_root = 0, H_miss = 0, first_c = -1, fits = 0, n_fits = 0
        Py_ssize_t n_win = 0, tot_r = 0, tot_n = 0, tot_blk = 0, tot_bed = 0, tot_z = 0
        Py_ssize_t a_idx, B, kb, kk, k_bed, w
        Py_ssize_t n_clus = 0, n_miss = 0, n_all_miss = 0, n_cap = 0, n_exact = 0
        Py_ssize_t min_B = 1 << 30, max_B = 0
        int build_status = 0, solve_status = 0, err_code = 0, max_iter, K
        Py_ssize_t err_idx = -1
        u64 min_mac_u, total_lost = 0
        double total_cost = 0.0
        bint miss_f
        const u8* blk_ptr = &block[0, 0] if M > 0 and H > 0 else NULL
        ClusterScratch sc = ClusterScratch() if scratch is None else scratch
        BatchJobSpec* job
        AdaptiveNode* node
        BatchWinInfo* wi
        u8* z_dst
        u8* r_dst
        u64* c_dst
        u64* n_dst
        u8[:, ::1] z_view

    if pos.shape[0] != M:
        raise ValueError("Adaptive bounds require positive minimum and matching variant positions")
    if minimum < 1:
        raise ValueError("Adaptive bounds require positive minimum and matching variant positions")
    if do_plink and (H & 1):
        raise ValueError("PLINK output requires diploid samples and 0..255 clusters")
    if W_b == 0:
        return (
            (0, 0, 0, 0, 0, 0, 0, 1 << 30, 0),
            np.empty((0, H), dtype=np.uint8),
            None,
            b"",
            bytearray(),
            b"" if do_medians else None,
            b"" if do_medians else None,
            b"" if do_medians else None,
            b"" if do_plink else None,
            [] if do_plink else None,
        )
    validateClusterParams(1, H, alpha, min_freq, min_mac, K_max, n_iter)
    max_iter = int(n_iter)
    min_mac_u = <u64>(H + 1) if min_mac > H else <u64>int(min_mac)
    if _grow(<void**>&sc.bat_jobs, &sc.cap_bat_jobs, W_b, sizeof(BatchJobSpec)) < 0:
        raise MemoryError("Cannot allocate batch job array")
    if flags is not None and len(flags) != W_b:
        raise ValueError("Missing-flag list length differs from batch")
    for bi in range(W_b):
        _, s0, s1 = specs[bi]
        B_root = s1 - s0
        if s0 < 0 or s1 <= s0 or s1 > M or B_root >= 2**32 - 1:
            raise ValueError("A window must have positive dimensions below uint32 limits")
        sc.bat_jobs[bi].s0 = s0
        sc.bat_jobs[bi].s1 = s1
        sc.bat_jobs[bi].miss = flags is not None and bool(flags[bi])

    with nogil:
        for bi in range(W_b):
            job = &sc.bat_jobs[bi]
            s0 = job.s0
            s1 = job.s1
            B_root = s1 - s0
            Q_root = (B_root + 63) >> 6
            miss_f = job.miss
            if miss_f and err_on_miss:
                err_code = -4
                err_idx = bi
                break
            sc.an_n = 0
            sc.an_u8_n = 0
            sc.an_u32_n = 0
            sc.an_u64_n = 0
            sc.par_X_n = 0
            sc.par_w_n = 0
            sc.par_map_n = 0
            fits = 0
            build_status = buildAdaptiveRoot(
                sc, blk_ptr + s0 * H, B_root, H, Q_root, miss_f, &U_root, &H_miss, &first_c
            )
            if build_status < 0:
                err_code = build_status
                err_idx = bi
                break
            solve_status = solveAdaptiveNogil(
                sc, blk_ptr + s0 * H, B_root, H, Q_root, U_root, H_miss, first_c, 0, B_root,
                -1, -1, -1, 0, Q_root, U_root,
                minimum, alpha, min_freq, min_mac_u, K_max, max_iter, 1e300,
                &total_cost, &total_lost, &fits,
            )
            if solve_status == -1:
                err_code = -1
                err_idx = bi
                break
            if solve_status == -2:
                err_code = 1
                err_idx = bi
                break
            if solve_status == -3:
                err_code = 2
                err_idx = bi
                break
            if solve_status == 0:
                err_code = -3
                err_idx = bi
                break
            n_fits += fits
            for a_idx in range(sc.an_n):
                node = &sc.an_nodes[a_idx]
                B = node.end - node.beg
                K = node.K
                kb = <Py_ssize_t>K * B
                kk = (<Py_ssize_t>K * K) if (do_medians and K > 0) else 0
                k_bed = (<Py_ssize_t>K * row_bytes) if (do_plink and K > 0) else 0
                if (
                    kb > SSIZE_MAX_VAL - tot_r
                    or K > SSIZE_MAX_VAL - tot_n
                    or kk > SSIZE_MAX_VAL - tot_blk
                    or k_bed > SSIZE_MAX_VAL - tot_bed
                    or H > SSIZE_MAX_VAL - tot_z
                    or sc.ensureBat(
                        n_win + 1, tot_r + kb, tot_n + K, tot_blk + kk, tot_bed + k_bed, tot_z + H
                    ) < 0
                ):
                    err_code = -1
                    err_idx = bi
                    break
                z_dst = sc.bat_z + tot_z
                r_dst = sc.bat_R + tot_r if K > 0 else NULL
                c_dst = sc.bat_C + tot_r if K > 0 else NULL
                n_dst = sc.bat_n + tot_n if K > 0 else NULL
                exportAdaptiveNode(sc, node, H, U_root, H_miss, z_dst, r_dst, c_dst, n_dst)
                if K > 0:
                    if do_medians:
                        if likelihoodsInto(
                            sc, r_dst, c_dst, n_dst, K, B, sc.bat_blk + tot_blk
                        ) < 0:
                            err_code = -1
                            err_idx = bi
                            break
                    if do_plink and row_bytes > 0:
                        plinkEncode(
                            z_dst, N, K, row_bytes, (H - node.H_obs) > 0, sc.bat_bed + tot_bed
                        )
                wi = &sc.bat_win[n_win]
                wi.block_i = bi
                wi.beg = node.beg
                wi.end = node.end
                wi.r_off = tot_r
                wi.c_off = tot_r
                wi.n_off = tot_n
                wi.miss = H - node.H_obs
                wi.K = K
                wi.capped = node.capped
                wi.exact = node.exact
                n_win += 1
                tot_r += kb
                tot_n += K
                tot_blk += kk
                tot_bed += k_bed
                tot_z += H
            if err_code != 0:
                break

    if err_code != 0:
        raiseBatchError(err_code, specs[err_idx][0], n_iter)

    if z_pool is not None:
        z_raw = acquireBuffer(z_pool, n_win, H, np.uint8)
        z_buf = z_raw[:n_win]
    else:
        z_raw = None
        z_buf = np.empty((n_win, H), dtype=np.uint8)
    if n_win > 0 and H > 0:
        z_view = z_buf
        if z_view.shape[0] != n_win or z_view.shape[1] != H:
            raise ValueError("Adaptive output buffer dimensions differ from batch")
        memcpy(&z_view[0, 0], sc.bat_z, <size_t>tot_z)

    win_parts = []
    fit_key = bytearray()
    wix_parts = [] if do_medians else None
    bim = [] if do_plink else None
    for w in range(n_win):
        wi = &sc.bat_win[w]
        bi = wi.block_i
        base_meta = specs[bi][0]
        s0 = sc.bat_jobs[bi].s0
        B = wi.end - wi.beg
        win_idx = base_meta[0] + wi.beg
        chrom = base_meta[1]
        win_beg = int(pos[s0 + wi.beg])
        win_end = int(pos[s0 + wi.end - 1])
        win_meta = (win_idx, chrom, win_beg, win_end, B)
        K = wi.K
        n_clus += K
        n_miss += wi.miss
        if K == 0:
            n_all_miss += 1
        if wi.capped:
            n_cap += 1
        if wi.exact:
            n_exact += 1
        if B < min_B:
            min_B = B
        if B > max_B:
            max_B = B
        hashWindowFit(
            fit_key, win_idx,
            sc.bat_R + wi.r_off if K > 0 else NULL,
            sc.bat_C + wi.c_off if K > 0 else NULL,
            sc.bat_n + wi.n_off if K > 0 else NULL,
            K, B,
        )
        win_parts.append(f"{chrom}\t{win_beg}\t{win_end}\t{win_end - win_beg}\t{B}\t{K}\n")
        if do_medians:
            wix_parts.append(f"{win_idx}\n")
        if do_plink:
            bim.append((win_meta, win_idx, win_idx + B, K))

    bcm = PyBytes_FromStringAndSize(<const char*>sc.bat_R, tot_r) if do_medians else None
    blk = (
        PyBytes_FromStringAndSize(<const char*>sc.bat_blk, tot_blk * <Py_ssize_t>sizeof(float))
        if do_medians
        else None
    )
    bed = PyBytes_FromStringAndSize(<const char*>sc.bat_bed, tot_bed) if do_plink else None
    counts = (n_win, n_clus, n_miss, n_all_miss, n_cap, n_exact, n_fits, min_B, max_B)
    win = "".join(win_parts).encode()
    wix = "".join(wix_parts).encode() if do_medians else None
    return counts, z_buf, z_raw, win, fit_key, bcm, blk, wix, bed, bim


### Reusable per-worker prediction scratch with O(1)-reset generation lookup tables
cdef class PredictScratch:
    cdef:
        u64* X
        u64* R
        u8* miss
        uint16_t* dir_gv
        uint16_t[256] dir8_gv
        hapla_slot64_t* ht64
        hapla_slot32_t* ht32
        u32* miss_h
        u32* dup_h
        u32* dup_u
        u8* miss_dst
        u32* tmp_d
        u32[256] pop_R
        u8[256] act_idx
        Py_ssize_t cap_x
        Py_ssize_t cap_r
        Py_ssize_t cap_h
        Py_ssize_t cap_m
        Py_ssize_t cap_ht64
        Py_ssize_t cap_ht32
        Py_ssize_t cap_tmp_d
        u8 cur_dir_gen
        u8 cur_dir8_gen
        u32 cur_ht64_gen
        u32 cur_ht32_gen

    ### Initialize prediction scratch pointers and cluster index map
    def __cinit__(self):
        cdef int k
        self.X = NULL
        self.R = NULL
        self.miss = NULL
        self.dir_gv = NULL
        self.ht64 = NULL
        self.ht32 = NULL
        self.miss_h = NULL
        self.dup_h = NULL
        self.dup_u = NULL
        self.miss_dst = NULL
        self.tmp_d = NULL
        self.cap_ht64 = 0
        self.cap_ht32 = 0
        self.cap_tmp_d = 0
        self.cur_dir_gen = 0
        self.cur_dir8_gen = 0
        self.cur_ht64_gen = 0
        self.cur_ht32_gen = 0
        memset(self.dir8_gv, 0, sizeof(self.dir8_gv))
        for k in range(256):
            self.act_idx[k] = <u8>k

    ### Release prediction scratch buffers
    def __dealloc__(self):
        free(self.X)
        free(self.R)
        free(self.miss)
        free(self.dir_gv)
        free(self.ht64)
        free(self.ht32)
        free(self.miss_h)
        free(self.dup_h)
        free(self.dup_u)
        free(self.miss_dst)
        free(self.tmp_d)

    ### Ensure packed haplotype, median, and missing-flag capacities
    cdef int ensure(
        self, Py_ssize_t x_words, Py_ssize_t r_words, Py_ssize_t H, bint need_miss
    ) noexcept nogil:
        if _grow(<void**>&self.X, &self.cap_x, x_words, sizeof(u64)) < 0:
            return -1
        if _grow(<void**>&self.R, &self.cap_r, r_words, sizeof(u64)) < 0:
            return -1
        if need_miss and _grow(<void**>&self.miss, &self.cap_h, H, sizeof(u8)) < 0:
            return -1
        return 0

    ### Allocate 16-bit direct-mapped lookup table on first use
    cdef int ensureDirect(self) noexcept nogil:
        if self.dir_gv == NULL:
            self.dir_gv = <uint16_t*>malloc(65536 * sizeof(uint16_t))
            if self.dir_gv == NULL:
                return -1
            memset(self.dir_gv, 0, 65536 * sizeof(uint16_t))
            self.cur_dir_gen = 0
        return 0

    ### Ensure miss/duplicate batch buffers for hashed prediction
    cdef int ensureMissBufs(self, Py_ssize_t H, bint need_tmp) noexcept nogil:
        cdef Py_ssize_t c
        if H > self.cap_m:
            c = self.cap_m
            if _grow(<void**>&self.miss_h, &c, H, sizeof(u32)) < 0:
                return -1
            c = self.cap_m
            if _grow(<void**>&self.dup_h, &c, H, sizeof(u32)) < 0:
                return -1
            c = self.cap_m
            if _grow(<void**>&self.dup_u, &c, H, sizeof(u32)) < 0:
                return -1
            c = self.cap_m
            if _grow(<void**>&self.miss_dst, &c, H, sizeof(u8)) < 0:
                return -1
            self.cap_m = H
        if need_tmp and _grow(<void**>&self.tmp_d, &self.cap_tmp_d, H, sizeof(u32)) < 0:
            return -1
        return 0

    ### Allocate or grow Q==1 interleaved hash table (4K..64K slots) and miss buffers
    cdef int ensureHash64(self, Py_ssize_t H, u32* out_mask, int* out_shift) noexcept nogil:
        cdef Py_ssize_t cap = 4096
        cdef void* p
        while cap < 65536 and cap < (H << 1):
            cap <<= 1
        if cap > self.cap_ht64:
            p = realloc(self.ht64, <size_t>cap * sizeof(hapla_slot64_t))
            if p == NULL:
                return -1
            self.ht64 = <hapla_slot64_t*>p
            memset(self.ht64, 0, <size_t>cap * sizeof(hapla_slot64_t))
            self.cap_ht64 = cap
            self.cur_ht64_gen = 0
        if self.ensureMissBufs(H, True) < 0:
            return -1
        out_mask[0] = <u32>(self.cap_ht64 - 1)
        out_shift[0] = hashShift(self.cap_ht64)
        return 0

    ### Allocate or grow Q>=2 interleaved hash table (4K..64K slots) and miss buffers
    cdef int ensureHashMulti(self, Py_ssize_t H, u32* out_mask, int* out_shift) noexcept nogil:
        cdef Py_ssize_t cap = 4096
        cdef void* p
        while cap < 65536 and cap < (H << 1):
            cap <<= 1
        if cap > self.cap_ht32:
            p = realloc(self.ht32, <size_t>cap * sizeof(hapla_slot32_t))
            if p == NULL:
                return -1
            self.ht32 = <hapla_slot32_t*>p
            memset(self.ht32, 0, <size_t>cap * sizeof(hapla_slot32_t))
            self.cap_ht32 = cap
            self.cur_ht32_gen = 0
        if self.ensureMissBufs(H, False) < 0:
            return -1
        out_mask[0] = <u32>(self.cap_ht32 - 1)
        out_shift[0] = hashShift(self.cap_ht32)
        return 0


### Core GIL-free nearest-median prediction into a preallocated label buffer
cdef Py_ssize_t predictInto(
    const u8* g_ptr,
    const u8* m_ptr,
    Py_ssize_t B,
    Py_ssize_t H,
    Py_ssize_t K,
    bint missing,
    PredictScratch sc,
    u8* lbl_ptr,
    int* out_bad,
    int* out_mem,
) noexcept nogil:
    cdef:
        Py_ssize_t Q = (B + 63) >> 6, h0, T, q, j_beg, bits, t, n_miss = 0
        int bad = 0, mem_err = 0, fast_pack = 0, ht_shift = 0
        u32 ht_mask = 0
        u64[1024] tile_x
        u8* miss_ptr = NULL
        u64* x_ptr
        u64* r_ptr

    if sc.ensure(H * Q, max(<Py_ssize_t>1, K * Q), H, missing) != 0:
        out_mem[0] = 1
        return 0
    x_ptr = sc.X
    r_ptr = sc.R
    if not missing and B <= 16 and H >= 64 and K >= 2:
        if B <= 8:
            bad = hapla_pack_b8_u8(g_ptr, H, B, <u8*>x_ptr)
            fast_pack = 1
        else:
            bad = hapla_pack_b16_u16(g_ptr, H, B, <uint16_t*>x_ptr)
            fast_pack = 2
    else:
        if missing:
            miss_ptr = sc.miss
            memset(miss_ptr, 0, <size_t>H)
        h0 = 0
        while h0 < H and not bad:
            T = min(<Py_ssize_t>1024, H - h0)
            if Q == 1:
                if missing:
                    bad = hapla_pack_word_missing(
                        g_ptr, H, 0, B, h0, T, x_ptr + h0, NULL, miss_ptr + h0
                    )
                else:
                    bad = hapla_pack_word_complete(g_ptr, H, 0, B, h0, T, x_ptr + h0)
            else:
                for q in range(Q):
                    j_beg = q << 6
                    bits = min(<Py_ssize_t>64, B - j_beg)
                    if missing:
                        bad = hapla_pack_word_missing(
                            g_ptr, H, j_beg, bits, h0, T, tile_x, NULL, miss_ptr + h0
                        )
                    else:
                        bad = hapla_pack_word_complete(g_ptr, H, j_beg, bits, h0, T, tile_x)
                    if bad:
                        break
                    for t in range(T):
                        x_ptr[(h0 + t) * Q + q] = tile_x[t]
            h0 += T

    if not bad and K > 0:
        bad = hapla_pack_medians(m_ptr, K, B, Q, r_ptr)

    if not bad:
        if K == 0:
            memset(lbl_ptr, 255, <size_t>H)
            n_miss = H
        elif K == 1:
            if missing:
                for t in range(H):
                    if miss_ptr[t]:
                        lbl_ptr[t] = 255
                        n_miss += 1
                    else:
                        lbl_ptr[t] = 0
            else:
                memset(lbl_ptr, 0, <size_t>H)
        elif B <= 8 and H >= 64:
            sc.cur_dir8_gen = <u8>(sc.cur_dir8_gen + 1)
            if sc.cur_dir8_gen == 0:
                memset(sc.dir8_gv, 0, 256 * sizeof(uint16_t))
                sc.cur_dir8_gen = 1
            if fast_pack == 1:
                n_miss = hapla_predict_direct_b8_u8(
                    <const u8*>x_ptr, r_ptr, sc.act_idx, <int>K, H, <u32>B,
                    sc.dir8_gv, sc.cur_dir8_gen, lbl_ptr,
                )
            else:
                n_miss = hapla_predict_direct_b16(
                    x_ptr, miss_ptr, r_ptr, sc.act_idx, <int>K, H, <u32>B,
                    sc.dir8_gv, sc.cur_dir8_gen, lbl_ptr,
                )
        elif B <= 16 and H >= 64:
            if sc.ensureDirect() != 0:
                mem_err = 1
            else:
                sc.cur_dir_gen = <u8>(sc.cur_dir_gen + 1)
                if sc.cur_dir_gen == 0:
                    memset(sc.dir_gv, 0, 65536 * sizeof(uint16_t))
                    sc.cur_dir_gen = 1
                if fast_pack == 2:
                    n_miss = hapla_predict_direct_b16_u16(
                        <const uint16_t*>x_ptr, r_ptr, sc.act_idx, <int>K, H, <u32>B,
                        sc.dir_gv, sc.cur_dir_gen, lbl_ptr,
                    )
                else:
                    n_miss = hapla_predict_direct_b16(
                        x_ptr, miss_ptr, r_ptr, sc.act_idx, <int>K, H, <u32>B,
                        sc.dir_gv, sc.cur_dir_gen, lbl_ptr,
                    )
        elif H >= 64 and H < <Py_ssize_t>0x7FFFFFFF and K >= 4:
            if Q == 1:
                if sc.ensureHash64(H, &ht_mask, &ht_shift) != 0:
                    mem_err = 1
                else:
                    sc.cur_ht64_gen = (sc.cur_ht64_gen + 1) & 0xFFFFFFu
                    if sc.cur_ht64_gen == 0:
                        memset(sc.ht64, 0, <size_t>sc.cap_ht64 * sizeof(hapla_slot64_t))
                        sc.cur_ht64_gen = 1
                    n_miss = hapla_predict_hashed_q1(
                        x_ptr, miss_ptr, r_ptr, sc.act_idx, <int>K, H, <u32>B,
                        sc.ht64, ht_mask, ht_shift, sc.miss_h, sc.dup_h, sc.dup_u,
                        sc.miss_dst, sc.tmp_d, sc.cur_ht64_gen, lbl_ptr,
                    )
            else:
                if sc.ensureHashMulti(H, &ht_mask, &ht_shift) != 0:
                    mem_err = 1
                else:
                    sc.cur_ht32_gen = (sc.cur_ht32_gen + 1) & 0xFFFFFFu
                    if sc.cur_ht32_gen == 0:
                        memset(sc.ht32, 0, <size_t>sc.cap_ht32 * sizeof(hapla_slot32_t))
                        sc.cur_ht32_gen = 1
                    if Q > 16:
                        hapla_pop_rows(r_ptr, sc.pop_R, K, Q)
                    n_miss = hapla_predict_hashed_multi(
                        x_ptr, miss_ptr, r_ptr, sc.pop_R, sc.act_idx, <int>K, H, Q, <u32>B,
                        sc.ht32, ht_mask, ht_shift, sc.miss_h, sc.dup_h, sc.dup_u, sc.miss_dst,
                        sc.cur_ht32_gen, lbl_ptr,
                    )
        else:
            if Q > 16:
                hapla_pop_rows(r_ptr, sc.pop_R, K, Q)
            n_miss = hapla_predict_scan(
                x_ptr, miss_ptr, r_ptr, sc.pop_R, sc.act_idx, <int>K, H, Q, <u32>B, lbl_ptr,
            )

    out_bad[0] = bad
    out_mem[0] = mem_err
    return n_miss


### Assign complete haplotypes into a caller-owned output row and return missing count
def predictWindow(
    const u8[:, ::1] G,
    const u8[:, ::1] medians,
    u8[::1] out,
    bint missing = True,
    PredictScratch scratch = None,
):
    cdef:
        Py_ssize_t B = G.shape[0], H = G.shape[1], K = medians.shape[0], n_miss = 0
        int bad = 0, mem_err = 0
        const u8* g_ptr = NULL
        const u8* m_ptr = NULL
        PredictScratch sc
    if B < 1 or B >= 2**32 - 1 or H < 1 or out.shape[0] != H or medians.shape[1] != B or K > 255:
        raise ValueError("Invalid prediction genotype/median dimensions")
    g_ptr = &G[0, 0]
    m_ptr = &medians[0, 0] if K > 0 else NULL
    sc = scratch if scratch is not None else PredictScratch()
    with nogil:
        n_miss = predictInto(g_ptr, m_ptr, B, H, K, missing, sc, &out[0], &bad, &mem_err)
    if mem_err:
        raise MemoryError("Cannot allocate prediction scratch buffers")
    if bad:
        raise ValueError("Prediction requires binary medians and binary or missing GT")
    return n_miss


### Predict an entire batch of windows and optional PLINK dosages in one nogil call
def predictBatchInto(
    const u8[:, ::1] block,
    const u8[::1] R_arr,
    const int64_t[::1] s0s,
    const int64_t[::1] s1s,
    const int32_t[::1] Ks,
    const int64_t[::1] offs,
    const u8[::1] miss_flags,
    u8[:, ::1] z_buf,
    u8[:, ::1] bed_buf = None,
    PredictScratch scratch = None,
):
    cdef:
        Py_ssize_t W_b = s0s.shape[0], M = block.shape[0], H = block.shape[1], N = H >> 1
        Py_ssize_t R_len = R_arr.shape[0], row_bytes = (N + 3) >> 2
        Py_ssize_t i, s0, s1, B, off, k_off = 0, total_miss = 0, win_miss
        int K, bad = 0, mem_err = 0
        bint do_plink = bed_buf is not None
        bint has_mf = miss_flags is not None
        const u8* blk_ptr = NULL
        const u8* r_base = NULL
        const u8* mf_ptr = NULL
        u8* z_base = NULL
        u8* bed_base = NULL
        PredictScratch sc
    if (
        s1s.shape[0] != W_b or Ks.shape[0] != W_b or offs.shape[0] != W_b
        or z_buf.shape[0] != W_b or z_buf.shape[1] != H
        or (has_mf and miss_flags.shape[0] != W_b)
        or (do_plink and (H % 2 or bed_buf.shape[1] != row_bytes))
    ):
        raise ValueError("Invalid batch prediction dimensions")
    for i in range(W_b):
        s0, s1, K, off = s0s[i], s1s[i], Ks[i], offs[i]
        if s0 < 0 or s1 <= s0 or s1 > M:
            raise ValueError("Invalid batch window bounds or median slice")
        B = s1 - s0
        if (
            B >= 2**32 - 1 or K < 0 or K > 255
            or off < 0 or off > R_len or (K > 0 and B > (R_len - off) // K)
        ):
            raise ValueError("Invalid batch window bounds or median slice")
        k_off += K
    if do_plink and bed_buf.shape[0] != k_off:
        raise ValueError("PLINK batch buffer rows do not match total clusters")
    if W_b == 0 or H == 0:
        return 0
    blk_ptr = &block[0, 0] if M > 0 and H > 0 else NULL
    r_base = &R_arr[0] if R_len > 0 else NULL
    mf_ptr = &miss_flags[0] if has_mf else NULL
    z_base = &z_buf[0, 0]
    bed_base = &bed_buf[0, 0] if do_plink and bed_buf.shape[0] > 0 and row_bytes > 0 else NULL
    sc = scratch if scratch is not None else PredictScratch()
    k_off = 0
    with nogil:
        for i in range(W_b):
            s0, s1, K, off = s0s[i], s1s[i], Ks[i], offs[i]
            B = s1 - s0
            win_miss = predictInto(
                blk_ptr + s0 * H,
                r_base + off if K > 0 else NULL,
                B,
                H,
                K,
                mf_ptr[i] != 0 if has_mf else False,
                sc,
                z_base + i * H,
                &bad,
                &mem_err,
            )
            if mem_err or bad:
                break
            total_miss += win_miss
            if do_plink and K > 0 and row_bytes > 0:
                plinkEncode(
                    z_base + i * H, N, K, row_bytes, win_miss > 0, bed_base + k_off * row_bytes
                )
                k_off += K
    if mem_err:
        raise MemoryError("Cannot allocate prediction scratch buffers")
    if bad:
        raise ValueError("Prediction requires binary medians and binary or missing GT")
    return total_miss


### Format PLINK .bim rows for a whole batch directly in C
def formatBimBatch(specs, Py_ssize_t w_start):
    cdef:
        Py_ssize_t i, W_b = len(specs), total_K = 0, cap = 0, used = 0, clen
        int K
        int64_t beg, B
        bytes cb
        char* buf = NULL
        list cbytes = []
    for i in range(W_b):
        meta = specs[i][0]
        K = specs[i][3]
        if K > 0:
            cb = meta[1].encode("utf-8")
            clen = len(cb)
            if clen > 48 or w_start + i < 0 or meta[2] < 0 or meta[4] < 0 or K > 255:
                # Rare huge contig name or edge-case fields fall back to Python
                parts = []
                for j, sp in enumerate(specs):
                    _, chrom, b0, _, bw = sp[0]
                    kj = sp[3]
                    if kj > 0:
                        pre = f"{chrom}\t{chrom}_W{w_start + j}_K"
                        suf = f"_B{bw}\t0\t{b0}\tK\t0\n"
                        parts.append("".join([f"{pre}{k}{suf}" for k in range(1, kj + 1)]))
                return "".join(parts) if parts else None
            cbytes.append((cb, meta[2], meta[4], K, w_start + i))
            cap += <Py_ssize_t>K * (2 * clen + 96)
            total_K += K
    if total_K == 0:
        return None
    buf = <char*>malloc(<size_t>cap)
    if buf == NULL:
        raise MemoryError("Cannot allocate BIM formatting buffer")
    try:
        for cb, beg, B, K, w_idx in cbytes:
            used += <Py_ssize_t>hapla_fmt_bim_win(
                buf + used, <const char*>cb, <size_t>len(cb), w_idx, B, beg, K
            )
        return PyUnicode_FromStringAndSize(buf, used)
    finally:
        free(buf)
