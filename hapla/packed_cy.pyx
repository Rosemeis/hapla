# cython: language_level=3
# cython: boundscheck=False, wraparound=False, initializedcheck=False
# cython: cdivision=True
"""Exact weighted binary medians with packed distances and incremental updates."""

__author__ = "Jonas Meisner"

import math

import numpy as np

from libc.math cimport lgamma, log, log2
from libc.stdint cimport uint8_t, uint16_t, uint32_t, uint64_t
from libc.stdlib cimport free, malloc, realloc
from libc.string cimport memcpy, memset

ctypedef uint8_t u8
ctypedef uint32_t u32
ctypedef uint64_t u64

cdef u32 EMPTY = <u32>0xFFFFFFFF
cdef double LOG_1E5 = log(1e-5)
cdef double LOG_1M1E5 = log(1.0 - 1e-5)

cdef extern from *:
    """
    #include <stdint.h>
    #include <stddef.h>
    #include <string.h>

    #if defined(__aarch64__) || defined(_M_ARM64)
    #include <arm_neon.h>
    #define HAPLA_NEON 1
    #define HAPLA_SSE2 0
    #elif defined(__SSE2__)
    #include <emmintrin.h>
    #define HAPLA_NEON 0
    #define HAPLA_SSE2 1
    #else
    #define HAPLA_NEON 0
    #define HAPLA_SSE2 0
    #endif

    static inline unsigned hapla_ctz(unsigned long long value) {
        return (unsigned)__builtin_ctzll(value);
    }

    #if (defined(__x86_64__) || defined(_M_X64)) && !defined(__POPCNT__) \
        && (defined(__GNUC__) || defined(__clang__))
    #define HAPLA_X86_DISPATCH 1
    static inline unsigned hapla_popcount_sw(unsigned long long v) {
        v = v - ((v >> 1) & 0x5555555555555555ULL);
        v = (v & 0x3333333333333333ULL) + ((v >> 2) & 0x3333333333333333ULL);
        return (unsigned)((((v + (v >> 4)) & 0x0F0F0F0F0F0F0F0FULL)
            * 0x0101010101010101ULL) >> 56);
    }
    static int hapla_popcnt_state = 0;
    static inline void hapla_init_cpu(void) {
        __builtin_cpu_init();
        hapla_popcnt_state = __builtin_cpu_supports("popcnt") ? 1 : 0;
    }
    static inline int hapla_use_popcnt(void) {
        return hapla_popcnt_state;
    }
    __attribute__((target("popcnt")))
    static unsigned hapla_popcount_hw(unsigned long long value) {
        return (unsigned)__builtin_popcountll(value);
    }
    static inline unsigned hapla_popcount(unsigned long long value) {
        return hapla_use_popcnt() ? hapla_popcount_hw(value) : hapla_popcount_sw(value);
    }
    #else
    #define HAPLA_X86_DISPATCH 0
    static inline void hapla_init_cpu(void) {}
    static inline unsigned hapla_popcount(unsigned long long value) {
        return (unsigned)__builtin_popcountll(value);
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
        uint8x16_t p01 = vpaddq_u8(c0, c1);
        uint8x16_t p23 = vpaddq_u8(c2, c3);
        return vpaddlq_u16(vpaddlq_u8(vpaddq_u8(p01, p23)));
    }

    static inline uint32x4_t hapla_pop4_multi_neon(
        const uint64_t *__restrict x,
        const uint64_t *__restrict b,
        Py_ssize_t Q
    ) {
        const uint64_t *__restrict b0 = b;
        const uint64_t *__restrict b1 = b + Q;
        const uint64_t *__restrict b2 = b + 2 * Q;
        const uint64_t *__restrict b3 = b + 3 * Q;
        uint8x16_t vx0 = vreinterpretq_u8_u64(vld1q_u64(x));
        uint8x16_t a0 = vcntq_u8(veorq_u8(vx0, vreinterpretq_u8_u64(vld1q_u64(b0))));
        uint8x16_t a1 = vcntq_u8(veorq_u8(vx0, vreinterpretq_u8_u64(vld1q_u64(b1))));
        uint8x16_t a2 = vcntq_u8(veorq_u8(vx0, vreinterpretq_u8_u64(vld1q_u64(b2))));
        uint8x16_t a3 = vcntq_u8(veorq_u8(vx0, vreinterpretq_u8_u64(vld1q_u64(b3))));
        Py_ssize_t q = 2;
        for (; q + 2 <= Q; q += 2) {
            uint8x16_t vx = vreinterpretq_u8_u64(vld1q_u64(x + q));
            a0 = vaddq_u8(a0, vcntq_u8(veorq_u8(vx, vreinterpretq_u8_u64(vld1q_u64(b0 + q)))));
            a1 = vaddq_u8(a1, vcntq_u8(veorq_u8(vx, vreinterpretq_u8_u64(vld1q_u64(b1 + q)))));
            a2 = vaddq_u8(a2, vcntq_u8(veorq_u8(vx, vreinterpretq_u8_u64(vld1q_u64(b2 + q)))));
            a3 = vaddq_u8(a3, vcntq_u8(veorq_u8(vx, vreinterpretq_u8_u64(vld1q_u64(b3 + q)))));
        }
        uint16x8_t p01 = vpaddq_u16(vpaddlq_u8(a0), vpaddlq_u8(a1));
        uint16x8_t p23 = vpaddq_u16(vpaddlq_u8(a2), vpaddlq_u8(a3));
        uint32x4_t d4 = vpaddlq_u16(vpaddq_u16(p01, p23));
        if (q < Q) {
            uint64_t tail_b[4] = {b0[q], b1[q], b2[q], b3[q]};
            d4 = vaddq_u32(d4, hapla_pop4_q1_neon(x[q], tail_b));
        }
        return d4;
    }

    static inline uint32_t hapla_dist_words(
        const uint64_t *__restrict a,
        const uint64_t *__restrict b,
        Py_ssize_t Q
    ) {
        if (Q == 1) {
            return (unsigned)__builtin_popcountll(a[0] ^ b[0]);
        }
        if (Q == 2) {
            uint8x16_t d = veorq_u8(
                vreinterpretq_u8_u64(vld1q_u64(a)),
                vreinterpretq_u8_u64(vld1q_u64(b))
            );
            return (uint32_t)vaddlvq_u8(vcntq_u8(d));
        }
        uint32_t total = 0;
        Py_ssize_t q = 0;
        while (q + 2 <= Q) {
            uint8x16_t acc = vdupq_n_u8(0);
            Py_ssize_t end = q + 60;
            if (end > Q) end = Q;
            for (; q + 2 <= end; q += 2) {
                uint8x16_t va = vreinterpretq_u8_u64(vld1q_u64(a + q));
                uint8x16_t vb = vreinterpretq_u8_u64(vld1q_u64(b + q));
                acc = vaddq_u8(acc, vcntq_u8(veorq_u8(va, vb)));
            }
            total += (uint32_t)vaddlvq_u8(acc);
        }
        if (q < Q) {
            total += (unsigned)__builtin_popcountll(a[q] ^ b[q]);
        }
        return total;
    }

    static uint8_t hapla_best_q1(
        uint64_t x,
        const uint64_t *__restrict R_act,
        const uint8_t *__restrict act_idx,
        int n_act,
        uint32_t B,
        uint32_t *__restrict best_out
    ) {
        uint32_t best = B + 1;
        uint8_t dst = 0;
        int m = 0;
        for (; m + 4 <= n_act; m += 4) {
            uint32x4_t d4 = hapla_pop4_q1_neon(x, R_act + m);
            if (vminvq_u32(d4) <= best) {
                uint32_t ds[4];
                vst1q_u32(ds, d4);
                if (ds[0] <= best) { best = ds[0]; dst = act_idx[m + 0]; }
                if (ds[1] <= best) { best = ds[1]; dst = act_idx[m + 1]; }
                if (ds[2] <= best) { best = ds[2]; dst = act_idx[m + 2]; }
                if (ds[3] <= best) { best = ds[3]; dst = act_idx[m + 3]; }
            }
        }
        for (; m < n_act; m++) {
            uint32_t d = (unsigned)__builtin_popcountll(x ^ R_act[m]);
            if (d <= best) { best = d; dst = act_idx[m]; }
        }
        *best_out = best;
        return dst;
    }

    static uint8_t hapla_best_q2(
        const uint64_t *__restrict x,
        const uint64_t *__restrict R_act,
        const uint8_t *__restrict act_idx,
        int n_act,
        uint32_t B,
        uint32_t *__restrict best_out
    ) {
        uint8x16_t vx = vreinterpretq_u8_u64(vld1q_u64(x));
        uint32_t best = B + 1;
        uint8_t dst = 0;
        int m = 0;
        for (; m + 4 <= n_act; m += 4) {
            uint32x4_t d4 = hapla_pop4_q2_neon(vx, R_act + (Py_ssize_t)m * 2);
            if (vminvq_u32(d4) <= best) {
                uint32_t ds[4];
                vst1q_u32(ds, d4);
                if (ds[0] <= best) { best = ds[0]; dst = act_idx[m + 0]; }
                if (ds[1] <= best) { best = ds[1]; dst = act_idx[m + 1]; }
                if (ds[2] <= best) { best = ds[2]; dst = act_idx[m + 2]; }
                if (ds[3] <= best) { best = ds[3]; dst = act_idx[m + 3]; }
            }
        }
        for (; m < n_act; m++) {
            uint8x16_t vr = vreinterpretq_u8_u64(vld1q_u64(R_act + (Py_ssize_t)m * 2));
            uint32_t d = (uint32_t)vaddlvq_u8(vcntq_u8(veorq_u8(vx, vr)));
            if (d <= best) { best = d; dst = act_idx[m]; }
        }
        *best_out = best;
        return dst;
    }

    static uint8_t hapla_best_multi(
        const uint64_t *__restrict x,
        uint32_t px,
        const uint64_t *__restrict R_act,
        const uint32_t *__restrict pop_R_act,
        const uint8_t *__restrict act_idx,
        int n_act,
        Py_ssize_t Q,
        uint32_t B,
        uint32_t *__restrict best_out
    ) {
        uint32_t best = B + 1;
        uint8_t dst = 0;
        if (Q <= 16) {
            int m = 0;
            for (; m + 4 <= n_act; m += 4) {
                uint32x4_t d4 = hapla_pop4_multi_neon(x, R_act + (Py_ssize_t)m * Q, Q);
                if (vminvq_u32(d4) <= best) {
                    uint32_t ds[4];
                    vst1q_u32(ds, d4);
                    if (ds[0] <= best) { best = ds[0]; dst = act_idx[m + 0]; }
                    if (ds[1] <= best) { best = ds[1]; dst = act_idx[m + 1]; }
                    if (ds[2] <= best) { best = ds[2]; dst = act_idx[m + 2]; }
                    if (ds[3] <= best) { best = ds[3]; dst = act_idx[m + 3]; }
                }
            }
            for (; m < n_act; m++) {
                uint32_t d = hapla_dist_words(x, R_act + (Py_ssize_t)m * Q, Q);
                if (d <= best) { best = d; dst = act_idx[m]; }
            }
        } else {
            for (int m = 0; m < n_act; m++) {
                uint32_t pr = pop_R_act[m];
                uint32_t lb = px >= pr ? px - pr : pr - px;
                if (lb > best) continue;
                const uint64_t *r = R_act + (Py_ssize_t)m * Q;
                uint32_t d = 0;
                Py_ssize_t q = 0;
                for (; q + 8 <= Q; q += 8) {
                    uint8x16_t acc = hapla_xor_cnt2_neon(x + q + 0, r + q + 0);
                    acc = vaddq_u8(acc, hapla_xor_cnt2_neon(x + q + 2, r + q + 2));
                    acc = vaddq_u8(acc, hapla_xor_cnt2_neon(x + q + 4, r + q + 4));
                    acc = vaddq_u8(acc, hapla_xor_cnt2_neon(x + q + 6, r + q + 6));
                    d += (uint32_t)vaddlvq_u8(acc);
                    if (d > best) break;
                }
                if (d <= best && q < Q) {
                    d += hapla_dist_words(x + q, r + q, Q - q);
                }
                if (d <= best) { best = d; dst = act_idx[m]; }
            }
        }
        *best_out = best;
        return dst;
    }

    static Py_ssize_t hapla_scan_chg1_q1(
        const uint64_t *__restrict X0,
        uint32_t *__restrict d_vec,
        const uint8_t *__restrict z,
        uint32_t *__restrict hit_idx,
        Py_ssize_t U,
        uint64_t r0,
        uint8_t k0,
        int is_max
    ) {
        Py_ssize_t n_hit = 0, i = 0;
        for (; i + 4 <= U; i += 4) {
            uint32x4_t d4 = hapla_pop4_q1_neon(r0, X0 + i);
            uint32x4_t b4 = vld1q_u32(d_vec + i);
            if (vmaxvq_u32(vcleq_u32(d4, b4))) {
                uint32_t ds[4];
                vst1q_u32(ds, d4);
                for (int t = 0; t < 4; t++) {
                    Py_ssize_t idx = i + t;
                    uint32_t d = ds[t], bi = d_vec[idx];
                    if (is_max ? (d <= bi && z[idx] != k0) : (d < bi || (d == bi && k0 > z[idx]))) {
                        d_vec[idx] = d;
                        hit_idx[n_hit++] = (uint32_t)idx;
                    }
                }
            }
        }
        for (; i < U; i++) {
            uint32_t d = (unsigned)__builtin_popcountll(X0[i] ^ r0), bi = d_vec[i];
            if (is_max ? (d <= bi && z[i] != k0) : (d < bi || (d == bi && k0 > z[i]))) {
                d_vec[i] = d;
                hit_idx[n_hit++] = (uint32_t)i;
            }
        }
        return n_hit;
    }

    static Py_ssize_t hapla_scan_chg_q1(
        const uint64_t *__restrict X0,
        uint32_t *__restrict d_vec,
        const uint8_t *__restrict z,
        const uint64_t *__restrict R_chg,
        const uint8_t *__restrict c_idx,
        int changed,
        uint32_t *__restrict hit_idx,
        uint8_t *__restrict hit_dst,
        Py_ssize_t U
    ) {
        Py_ssize_t n_hit = 0, i = 0;
        for (; i + 4 <= U; i += 4) {
            uint8x16_t x01 = vreinterpretq_u8_u64(vld1q_u64(X0 + i));
            uint8x16_t x23 = vreinterpretq_u8_u64(vld1q_u64(X0 + i + 2));
            uint32x4_t b4 = vld1q_u32(d_vec + i);
            uint32_t best4[4];
            uint8_t dst4[4];
            int init = 0;
            for (int m = 0; m < changed; m++) {
                uint8x16_t vr = vreinterpretq_u8_u64(vdupq_n_u64(R_chg[m]));
                uint32x4_t t01 = vpaddlq_u16(vpaddlq_u8(vcntq_u8(veorq_u8(vr, x01))));
                uint32x4_t t23 = vpaddlq_u16(vpaddlq_u8(vcntq_u8(veorq_u8(vr, x23))));
                uint32x4_t d4 = vpaddq_u32(t01, t23);
                if (vmaxvq_u32(vcleq_u32(d4, b4))) {
                    uint32_t ds[4];
                    vst1q_u32(ds, d4);
                    uint8_t k = c_idx[m];
                    if (!init) {
                        vst1q_u32(best4, b4);
                        dst4[0] = z[i + 0]; dst4[1] = z[i + 1];
                        dst4[2] = z[i + 2]; dst4[3] = z[i + 3];
                        init = 1;
                    }
                    int upd = 0;
                    for (int t = 0; t < 4; t++) {
                        if (ds[t] < best4[t] || (ds[t] == best4[t] && k > dst4[t])) {
                            best4[t] = ds[t];
                            dst4[t] = k;
                            upd = 1;
                        }
                    }
                    if (upd) b4 = vld1q_u32(best4);
                }
            }
            if (init) {
                for (int t = 0; t < 4; t++) {
                    if (dst4[t] != z[i + t]) {
                        d_vec[i + t] = best4[t];
                        hit_idx[n_hit] = (uint32_t)(i + t);
                        hit_dst[n_hit] = dst4[t];
                        n_hit++;
                    }
                }
            }
        }
        for (; i < U; i++) {
            uint64_t x = X0[i];
            uint32_t best = d_vec[i];
            uint8_t old = z[i], dst = old;
            for (int m = 0; m < changed; m++) {
                uint32_t d = (unsigned)__builtin_popcountll(x ^ R_chg[m]);
                uint8_t k = c_idx[m];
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

    static Py_ssize_t hapla_scan_chg1_q2(
        const uint64_t *__restrict X,
        uint32_t *__restrict d_vec,
        const uint8_t *__restrict z,
        const uint64_t *__restrict r0,
        uint8_t k0,
        int is_max,
        uint32_t *__restrict hit_idx,
        Py_ssize_t U
    ) {
        Py_ssize_t n_hit = 0, i = 0;
        uint8x16_t vr = vreinterpretq_u8_u64(vld1q_u64(r0));
        for (; i + 4 <= U; i += 4) {
            uint32x4_t d4 = hapla_pop4_q2_neon(vr, X + i * 2);
            uint32x4_t b4 = vld1q_u32(d_vec + i);
            if (vmaxvq_u32(vcleq_u32(d4, b4))) {
                uint32_t ds[4];
                vst1q_u32(ds, d4);
                for (int t = 0; t < 4; t++) {
                    Py_ssize_t idx = i + t;
                    uint32_t d = ds[t], bi = d_vec[idx];
                    if (is_max ? (d <= bi && z[idx] != k0) : (d < bi || (d == bi && k0 > z[idx]))) {
                        d_vec[idx] = d;
                        hit_idx[n_hit++] = (uint32_t)idx;
                    }
                }
            }
        }
        for (; i < U; i++) {
            uint8x16_t vx = vreinterpretq_u8_u64(vld1q_u64(X + i * 2));
            uint32_t d = (uint32_t)vaddlvq_u8(vcntq_u8(veorq_u8(vx, vr))), bi = d_vec[i];
            if (is_max ? (d <= bi && z[i] != k0) : (d < bi || (d == bi && k0 > z[i]))) {
                d_vec[i] = d;
                hit_idx[n_hit++] = (uint32_t)i;
            }
        }
        return n_hit;
    }

    static Py_ssize_t hapla_scan_chg_q2(
        const uint64_t *__restrict X,
        uint32_t *__restrict d_vec,
        const uint8_t *__restrict z,
        const uint64_t *__restrict R_chg,
        const uint8_t *__restrict c_idx,
        int changed,
        uint32_t *__restrict hit_idx,
        uint8_t *__restrict hit_dst,
        Py_ssize_t U
    ) {
        Py_ssize_t n_hit = 0, i = 0;
        for (; i + 4 <= U; i += 4) {
            uint8x16_t x0 = vreinterpretq_u8_u64(vld1q_u64(X + (i + 0) * 2));
            uint8x16_t x1 = vreinterpretq_u8_u64(vld1q_u64(X + (i + 1) * 2));
            uint8x16_t x2 = vreinterpretq_u8_u64(vld1q_u64(X + (i + 2) * 2));
            uint8x16_t x3 = vreinterpretq_u8_u64(vld1q_u64(X + (i + 3) * 2));
            uint32x4_t b4 = vld1q_u32(d_vec + i);
            uint32_t best4[4];
            uint8_t dst4[4];
            int init = 0;
            for (int m = 0; m < changed; m++) {
                uint8x16_t vr = vreinterpretq_u8_u64(vld1q_u64(R_chg + (Py_ssize_t)m * 2));
                uint8x16_t c0 = vcntq_u8(veorq_u8(vr, x0));
                uint8x16_t c1 = vcntq_u8(veorq_u8(vr, x1));
                uint8x16_t c2 = vcntq_u8(veorq_u8(vr, x2));
                uint8x16_t c3 = vcntq_u8(veorq_u8(vr, x3));
                uint8x16_t p01 = vpaddq_u8(c0, c1);
                uint8x16_t p23 = vpaddq_u8(c2, c3);
                uint32x4_t d4 = vpaddlq_u16(vpaddlq_u8(vpaddq_u8(p01, p23)));
                if (vmaxvq_u32(vcleq_u32(d4, b4))) {
                    uint32_t ds[4];
                    vst1q_u32(ds, d4);
                    uint8_t k = c_idx[m];
                    if (!init) {
                        vst1q_u32(best4, b4);
                        dst4[0] = z[i + 0]; dst4[1] = z[i + 1];
                        dst4[2] = z[i + 2]; dst4[3] = z[i + 3];
                        init = 1;
                    }
                    int upd = 0;
                    for (int t = 0; t < 4; t++) {
                        if (ds[t] < best4[t] || (ds[t] == best4[t] && k > dst4[t])) {
                            best4[t] = ds[t];
                            dst4[t] = k;
                            upd = 1;
                        }
                    }
                    if (upd) b4 = vld1q_u32(best4);
                }
            }
            if (init) {
                for (int t = 0; t < 4; t++) {
                    if (dst4[t] != z[i + t]) {
                        d_vec[i + t] = best4[t];
                        hit_idx[n_hit] = (uint32_t)(i + t);
                        hit_dst[n_hit] = dst4[t];
                        n_hit++;
                    }
                }
            }
        }
        for (; i < U; i++) {
            uint8x16_t vx = vreinterpretq_u8_u64(vld1q_u64(X + i * 2));
            uint32_t best = d_vec[i];
            uint8_t old = z[i], dst = old;
            for (int m = 0; m < changed; m++) {
                uint8x16_t vr = vreinterpretq_u8_u64(vld1q_u64(R_chg + (Py_ssize_t)m * 2));
                uint32_t d = (uint32_t)vaddlvq_u8(vcntq_u8(veorq_u8(vx, vr)));
                uint8_t k = c_idx[m];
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

    static Py_ssize_t hapla_scan_chg1_multi(
        const uint64_t *__restrict X,
        const uint32_t *__restrict pop_X,
        uint32_t *__restrict d_vec,
        const uint8_t *__restrict z,
        const uint64_t *__restrict r0,
        uint32_t pr0,
        uint8_t k0,
        int is_max,
        uint32_t *__restrict hit_idx,
        Py_ssize_t U,
        Py_ssize_t Q
    ) {
        Py_ssize_t n_hit = 0;
        if (Q <= 16) {
            Py_ssize_t i = 0;
            for (; i + 4 <= U; i += 4) {
                uint32x4_t d4 = hapla_pop4_multi_neon(r0, X + i * Q, Q);
                uint32x4_t b4 = vld1q_u32(d_vec + i);
                if (vmaxvq_u32(vcleq_u32(d4, b4))) {
                    uint32_t ds[4];
                    vst1q_u32(ds, d4);
                    for (int t = 0; t < 4; t++) {
                        Py_ssize_t idx = i + t;
                        uint32_t d = ds[t], bi = d_vec[idx];
                        if (
                            is_max
                            ? (d <= bi && z[idx] != k0)
                            : (d < bi || (d == bi && k0 > z[idx]))
                        ) {
                            d_vec[idx] = d;
                            hit_idx[n_hit++] = (uint32_t)idx;
                        }
                    }
                }
            }
            for (; i < U; i++) {
                uint32_t d = hapla_dist_words(X + i * Q, r0, Q);
                uint32_t bi = d_vec[i];
                if (is_max ? (d <= bi && z[i] != k0) : (d < bi || (d == bi && k0 > z[i]))) {
                    d_vec[i] = d;
                    hit_idx[n_hit++] = (uint32_t)i;
                }
            }
        } else {
            for (Py_ssize_t i = 0; i < U; i++) {
                uint32_t bi = d_vec[i];
                uint32_t px = pop_X[i];
                uint32_t lb = px >= pr0 ? px - pr0 : pr0 - px;
                if (lb > bi) continue;
                const uint64_t *xi = X + i * Q;
                uint32_t d = 0;
                Py_ssize_t q = 0;
                for (; q + 8 <= Q; q += 8) {
                    uint8x16_t acc = hapla_xor_cnt2_neon(xi + q + 0, r0 + q + 0);
                    acc = vaddq_u8(acc, hapla_xor_cnt2_neon(xi + q + 2, r0 + q + 2));
                    acc = vaddq_u8(acc, hapla_xor_cnt2_neon(xi + q + 4, r0 + q + 4));
                    acc = vaddq_u8(acc, hapla_xor_cnt2_neon(xi + q + 6, r0 + q + 6));
                    d += (uint32_t)vaddlvq_u8(acc);
                    if (d > bi) break;
                }
                if (d <= bi && q < Q) {
                    d += hapla_dist_words(xi + q, r0 + q, Q - q);
                }
                if (is_max ? (d <= bi && z[i] != k0) : (d < bi || (d == bi && k0 > z[i]))) {
                    d_vec[i] = d;
                    hit_idx[n_hit++] = (uint32_t)i;
                }
            }
        }
        return n_hit;
    }

    static Py_ssize_t hapla_scan_chg_multi(
        const uint64_t *__restrict X,
        const uint32_t *__restrict pop_X,
        uint32_t *__restrict d_vec,
        const uint8_t *__restrict z,
        const uint64_t *__restrict R_chg,
        const uint32_t *__restrict pop_R_chg,
        const uint8_t *__restrict c_idx,
        int changed,
        uint32_t *__restrict hit_idx,
        uint8_t *__restrict hit_dst,
        Py_ssize_t U,
        Py_ssize_t Q
    ) {
        Py_ssize_t n_hit = 0;
        if (Q <= 16) {
            Py_ssize_t i = 0;
            for (; i + 4 <= U; i += 4) {
                const uint64_t *xi4 = X + i * Q;
                uint32x4_t b4 = vld1q_u32(d_vec + i);
                uint32_t best4[4];
                uint8_t dst4[4];
                int init = 0;
                for (int m = 0; m < changed; m++) {
                    uint32x4_t d4 = hapla_pop4_multi_neon(R_chg + (Py_ssize_t)m * Q, xi4, Q);
                    if (vmaxvq_u32(vcleq_u32(d4, b4))) {
                        uint32_t ds[4];
                        vst1q_u32(ds, d4);
                        uint8_t k = c_idx[m];
                        if (!init) {
                            vst1q_u32(best4, b4);
                            dst4[0] = z[i + 0]; dst4[1] = z[i + 1];
                            dst4[2] = z[i + 2]; dst4[3] = z[i + 3];
                            init = 1;
                        }
                        int upd = 0;
                        for (int t = 0; t < 4; t++) {
                            if (ds[t] < best4[t] || (ds[t] == best4[t] && k > dst4[t])) {
                                best4[t] = ds[t];
                                dst4[t] = k;
                                upd = 1;
                            }
                        }
                        if (upd) b4 = vld1q_u32(best4);
                    }
                }
                if (init) {
                    for (int t = 0; t < 4; t++) {
                        if (dst4[t] != z[i + t]) {
                            d_vec[i + t] = best4[t];
                            hit_idx[n_hit] = (uint32_t)(i + t);
                            hit_dst[n_hit] = dst4[t];
                            n_hit++;
                        }
                    }
                }
            }
            for (; i < U; i++) {
                uint32_t best = d_vec[i];
                uint8_t old = z[i], dst = old;
                const uint64_t *xi = X + i * Q;
                for (int m = 0; m < changed; m++) {
                    uint32_t d = hapla_dist_words(xi, R_chg + (Py_ssize_t)m * Q, Q);
                    uint8_t k = c_idx[m];
                    if (d < best || (d == best && k > dst)) { best = d; dst = k; }
                }
                if (dst != old) {
                    d_vec[i] = best;
                    hit_idx[n_hit] = (uint32_t)i;
                    hit_dst[n_hit] = dst;
                    n_hit++;
                }
            }
        } else {
            for (Py_ssize_t i = 0; i < U; i++) {
                uint32_t best = d_vec[i];
                uint32_t px = pop_X[i];
                uint8_t old = z[i], dst = old;
                const uint64_t *xi = X + i * Q;
                for (int m = 0; m < changed; m++) {
                    uint32_t pr = pop_R_chg[m];
                    uint32_t lb = px >= pr ? px - pr : pr - px;
                    uint8_t k = c_idx[m];
                    if (lb > best || (lb == best && k <= dst)) continue;
                    const uint64_t *r = R_chg + (Py_ssize_t)m * Q;
                    uint32_t d = 0;
                    Py_ssize_t q = 0;
                    for (; q + 8 <= Q; q += 8) {
                        uint8x16_t acc = hapla_xor_cnt2_neon(xi + q + 0, r + q + 0);
                        acc = vaddq_u8(acc, hapla_xor_cnt2_neon(xi + q + 2, r + q + 2));
                        acc = vaddq_u8(acc, hapla_xor_cnt2_neon(xi + q + 4, r + q + 4));
                        acc = vaddq_u8(acc, hapla_xor_cnt2_neon(xi + q + 6, r + q + 6));
                        d += (uint32_t)vaddlvq_u8(acc);
                        if (d > best) break;
                    }
                    if (d <= best && q < Q) {
                        d += hapla_dist_words(xi + q, r + q, Q - q);
                    }
                    if (d < best || (d == best && k > dst)) { best = d; dst = k; }
                }
                if (dst != old) {
                    d_vec[i] = best;
                    hit_idx[n_hit] = (uint32_t)i;
                    hit_dst[n_hit] = dst;
                    n_hit++;
                }
            }
        }
        return n_hit;
    }

    static void hapla_pop_rows(
        const uint64_t *__restrict X,
        uint32_t *__restrict pop_X,
        Py_ssize_t U,
        Py_ssize_t Q
    ) {
        if (Q == 1) {
            Py_ssize_t i = 0;
            for (; i + 4 <= U; i += 4) {
                vst1q_u32(pop_X + i, hapla_pop4_q1_neon(0, X + i));
            }
            for (; i < U; i++) pop_X[i] = (unsigned)__builtin_popcountll(X[i]);
        } else if (Q == 2) {
            uint8x16_t zero = vdupq_n_u8(0);
            Py_ssize_t i = 0;
            for (; i + 4 <= U; i += 4) {
                vst1q_u32(pop_X + i, hapla_pop4_q2_neon(zero, X + i * 2));
            }
            for (; i < U; i++) {
                uint8x16_t vx = vreinterpretq_u8_u64(vld1q_u64(X + i * 2));
                pop_X[i] = (uint32_t)vaddlvq_u8(vcntq_u8(vx));
            }
        } else {
            for (Py_ssize_t i = 0; i < U; i++) {
                const uint64_t *xi = X + i * Q;
                uint32_t total = 0;
                Py_ssize_t q = 0;
                while (q + 2 <= Q) {
                    uint8x16_t acc = vdupq_n_u8(0);
                    Py_ssize_t end = q + 60;
                    if (end > Q) end = Q;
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

    static inline uint32_t hapla_dist_lim(
        const uint64_t *__restrict a,
        const uint64_t *__restrict b,
        Py_ssize_t Q,
        uint32_t best
    ) {
        if (Q == 1) {
            return (unsigned)__builtin_popcountll(a[0] ^ b[0]);
        }
        if (Q == 2) {
            uint8x16_t d = veorq_u8(
                vreinterpretq_u8_u64(vld1q_u64(a)),
                vreinterpretq_u8_u64(vld1q_u64(b))
            );
            return (uint32_t)vaddlvq_u8(vcntq_u8(d));
        }
        if (Q <= 8) {
            return hapla_dist_words(a, b, Q);
        }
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
        if (q < Q) {
            d += hapla_dist_words(a + q, b + q, Q - q);
        }
        return d;
    }

    static void hapla_best_tri(
        const uint64_t *__restrict X,
        const uint32_t *__restrict pts,
        const uint32_t *__restrict d0s,
        Py_ssize_t n_pts,
        const uint64_t *__restrict r_ref,
        const uint64_t *__restrict R_act,
        const uint8_t *__restrict act_idx,
        int n_act,
        int skip_k,
        Py_ssize_t Q,
        uint32_t B,
        uint32_t *__restrict d_vec,
        uint8_t *__restrict out_dst
    ) {
        uint64_t keys[256];
        uint32_t cc_ord[256];
        uint8_t ord_m[256];
        uint8_t k_ord[256];
        for (int m = 0; m < n_act; m++) {
            uint32_t cc = hapla_dist_words(r_ref, R_act + (Py_ssize_t)m * Q, Q);
            keys[m] = ((uint64_t)cc << 8) | (uint64_t)m;
        }
        int gap = 1;
        while (gap < n_act / 3) gap = gap * 3 + 1;
        while (gap >= 1) {
            for (int i = gap; i < n_act; i++) {
                uint64_t kv = keys[i];
                int j = i;
                while (j >= gap && keys[j - gap] > kv) {
                    keys[j] = keys[j - gap];
                    j -= gap;
                }
                keys[j] = kv;
            }
            gap /= 3;
        }
        for (int m = 0; m < n_act; m++) {
            uint8_t om = (uint8_t)(keys[m] & 255u);
            cc_ord[m] = (uint32_t)(keys[m] >> 8);
            ord_m[m] = om;
            k_ord[m] = act_idx[om];
        }
        if (Q == 1) {
            uint64_t R_ord[256];
            for (int m = 0; m < n_act; m++) R_ord[m] = R_act[ord_m[m]];
            for (Py_ssize_t t = 0; t < n_pts; t++) {
                Py_ssize_t idx = (Py_ssize_t)pts[t];
                uint64_t xi = X[idx];
                uint32_t d0 = d0s[t];
                uint32_t best = skip_k >= 0 ? d0 : (B + 1);
                uint8_t dst = skip_k >= 0 ? (uint8_t)skip_k : 0;
                for (int m = 0; m < n_act; m++) {
                    uint32_t cc_m = cc_ord[m];
                    if (cc_m > d0 && (cc_m - d0) > best) break;
                    uint8_t k = k_ord[m];
                    if ((int)k == skip_k) continue;
                    uint32_t lb = cc_m >= d0 ? cc_m - d0 : d0 - cc_m;
                    if (lb > best || (lb == best && k <= dst)) continue;
                    uint32_t d = (unsigned)__builtin_popcountll(xi ^ R_ord[m]);
                    if (d < best || (d == best && k > dst)) { best = d; dst = k; }
                }
                d_vec[idx] = best;
                out_dst[t] = dst;
            }
        } else {
            for (Py_ssize_t t = 0; t < n_pts; t++) {
                Py_ssize_t idx = (Py_ssize_t)pts[t];
                const uint64_t *xi = X + idx * Q;
                uint32_t d0 = d0s[t];
                uint32_t best = skip_k >= 0 ? d0 : (B + 1);
                uint8_t dst = skip_k >= 0 ? (uint8_t)skip_k : 0;
                for (int m = 0; m < n_act; m++) {
                    uint32_t cc_m = cc_ord[m];
                    if (cc_m > d0 && (cc_m - d0) > best) break;
                    uint8_t k = k_ord[m];
                    if ((int)k == skip_k) continue;
                    uint32_t lb = cc_m >= d0 ? cc_m - d0 : d0 - cc_m;
                    if (lb > best || (lb == best && k <= dst)) continue;
                    uint32_t d = hapla_dist_lim(xi, R_act + (Py_ssize_t)ord_m[m] * Q, Q, best);
                    if (d < best || (d == best && k > dst)) { best = d; dst = k; }
                }
                d_vec[idx] = best;
                out_dst[t] = dst;
            }
        }
    }

    static Py_ssize_t hapla_scan_chg_tri(
        const uint64_t *__restrict X,
        uint32_t *__restrict d_vec,
        const uint32_t *__restrict head,
        const uint32_t *__restrict next_u,
        const uint64_t *__restrict R,
        const uint64_t *__restrict R_chg,
        const uint8_t *__restrict act_idx,
        int n_act,
        const uint8_t *__restrict c_idx,
        int changed,
        uint32_t *__restrict rad,
        uint32_t *__restrict hit_idx,
        uint8_t *__restrict hit_dst,
        Py_ssize_t Q
    ) {
        Py_ssize_t n_hit = 0;
        uint8_t cand_m[256];
        uint8_t cand_k[256];
        uint32_t cand_dc[256];
        for (int a = 0; a < n_act; a++) {
            uint8_t c = act_idx[a];
            uint32_t cur = head[c];
            if (cur == 0xFFFFFFFFu) continue;
            const uint64_t *rc = R + (Py_ssize_t)c * Q;
            uint64_t rmax2 = (uint64_t)rad[c] << 1;
            int n_cand = 0;
            uint32_t min_dc = 0xFFFFFFFFu;
            for (int m = 0; m < changed; m++) {
                uint8_t k = c_idx[m];
                if (k == c) continue;
                uint32_t dc = hapla_dist_words(rc, R_chg + (Py_ssize_t)m * Q, Q);
                if ((uint64_t)dc > rmax2 || ((uint64_t)dc == rmax2 && k < c)) continue;
                cand_m[n_cand] = (uint8_t)m;
                cand_k[n_cand] = k;
                cand_dc[n_cand] = dc;
                if (dc < min_dc) min_dc = dc;
                n_cand++;
            }
            if (n_cand == 0) continue;
            uint32_t new_rad = 0;
            if (n_cand == 1) {
                uint8_t k0 = cand_k[0];
                uint32_t dc0 = cand_dc[0];
                const uint64_t *r0 = R_chg + (Py_ssize_t)cand_m[0] * Q;
                if (Q == 1) {
                    uint64_t r0w = r0[0];
                    while (cur != 0xFFFFFFFFu) {
                        uint32_t bi = d_vec[cur];
                        uint64_t bi2 = (uint64_t)bi << 1;
                        if (bi2 > (uint64_t)dc0 || (bi2 == (uint64_t)dc0 && k0 > c)) {
                            uint32_t d = (unsigned)__builtin_popcountll(X[cur] ^ r0w);
                            if (d < bi || (d == bi && k0 > c)) {
                                d_vec[cur] = d;
                                hit_idx[n_hit] = cur;
                                hit_dst[n_hit] = k0;
                                n_hit++;
                                cur = next_u[cur];
                                continue;
                            }
                        }
                        if (bi > new_rad) new_rad = bi;
                        cur = next_u[cur];
                    }
                } else {
                    while (cur != 0xFFFFFFFFu) {
                        uint32_t bi = d_vec[cur];
                        uint64_t bi2 = (uint64_t)bi << 1;
                        if (bi2 > (uint64_t)dc0 || (bi2 == (uint64_t)dc0 && k0 > c)) {
                            uint32_t d = hapla_dist_lim(X + (Py_ssize_t)cur * Q, r0, Q, bi);
                            if (d < bi || (d == bi && k0 > c)) {
                                d_vec[cur] = d;
                                hit_idx[n_hit] = cur;
                                hit_dst[n_hit] = k0;
                                n_hit++;
                                cur = next_u[cur];
                                continue;
                            }
                        }
                        if (bi > new_rad) new_rad = bi;
                        cur = next_u[cur];
                    }
                }
            } else if (Q == 1) {
                uint64_t cand_r[256];
                for (int m = 0; m < n_cand; m++) cand_r[m] = R_chg[cand_m[m]];
                while (cur != 0xFFFFFFFFu) {
                    uint32_t bi = d_vec[cur];
                    if (((uint64_t)bi << 1) < (uint64_t)min_dc) {
                        if (bi > new_rad) new_rad = bi;
                        cur = next_u[cur];
                        continue;
                    }
                    uint64_t xi = X[cur];
                    uint32_t best = bi;
                    uint8_t dst = c;
                    for (int m = 0; m < n_cand; m++) {
                        uint32_t dc = cand_dc[m];
                        uint8_t k = cand_k[m];
                        uint32_t lb = dc >= bi ? dc - bi : bi - dc;
                        if (lb > best || (lb == best && k <= dst)) continue;
                        uint32_t d = (unsigned)__builtin_popcountll(xi ^ cand_r[m]);
                        if (d < best || (d == best && k > dst)) { best = d; dst = k; }
                    }
                    if (dst != c) {
                        d_vec[cur] = best;
                        hit_idx[n_hit] = cur;
                        hit_dst[n_hit] = dst;
                        n_hit++;
                    } else if (bi > new_rad) {
                        new_rad = bi;
                    }
                    cur = next_u[cur];
                }
            } else {
                while (cur != 0xFFFFFFFFu) {
                    uint32_t bi = d_vec[cur];
                    if (((uint64_t)bi << 1) < (uint64_t)min_dc) {
                        if (bi > new_rad) new_rad = bi;
                        cur = next_u[cur];
                        continue;
                    }
                    const uint64_t *xi = X + (Py_ssize_t)cur * Q;
                    uint32_t best = bi;
                    uint8_t dst = c;
                    for (int m = 0; m < n_cand; m++) {
                        uint32_t dc = cand_dc[m];
                        uint8_t k = cand_k[m];
                        uint32_t lb = dc >= bi ? dc - bi : bi - dc;
                        if (lb > best || (lb == best && k <= dst)) continue;
                        uint32_t d = hapla_dist_lim(xi, R_chg + (Py_ssize_t)cand_m[m] * Q, Q, best);
                        if (d < best || (d == best && k > dst)) { best = d; dst = k; }
                    }
                    if (dst != c) {
                        d_vec[cur] = best;
                        hit_idx[n_hit] = cur;
                        hit_dst[n_hit] = dst;
                        n_hit++;
                    } else if (bi > new_rad) {
                        new_rad = bi;
                    }
                    cur = next_u[cur];
                }
            }
            rad[c] = new_rad;
        }
        return n_hit;
    }

    static inline uint64_t hapla_median_word(
        const uint32_t *__restrict crow,
        Py_ssize_t bits,
        uint32_t half
    ) {
        uint64_t word = 0;
        Py_ssize_t j = 0;
        if (bits >= 16) {
            uint32x4_t vhalf = vdupq_n_u32(half);
            const uint8x16_t vbit = {1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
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
                    vuzp1q_u8(vreinterpretq_u8_u16(m01), vreinterpretq_u8_u16(m23)),
                    vbit
                );
                uint64_t lo = (uint64_t)vaddv_u8(vget_low_u8(b));
                uint64_t hi = (uint64_t)vaddv_u8(vget_high_u8(b));
                word |= (lo | (hi << 8)) << j;
            }
        }
        for (; j < bits; j++) {
            word |= ((uint64_t)(crow[j] > half)) << j;
        }
        return word;
    }

    #else

    #define HAPLA_DEF_KERNELS(SFX, ATTR, POP)                                                      \
    ATTR static uint32_t hapla_dist_words_##SFX(                                                   \
        const uint64_t *__restrict a,                                                              \
        const uint64_t *__restrict b,                                                              \
        Py_ssize_t Q                                                                               \
    ) {                                                                                            \
        uint32_t d = 0;                                                                            \
        for (Py_ssize_t q = 0; q < Q; q++) d += POP(a[q] ^ b[q]);                                  \
        return d;                                                                                  \
    }                                                                                              \
                                                                                                   \
    ATTR static inline uint32_t hapla_dist_lim_##SFX(                                              \
        const uint64_t *__restrict a,                                                              \
        const uint64_t *__restrict b,                                                              \
        Py_ssize_t Q,                                                                              \
        uint32_t best                                                                              \
    ) {                                                                                            \
        if (Q == 1) return POP(a[0] ^ b[0]);                                                       \
        if (Q == 2) return POP(a[0] ^ b[0]) + POP(a[1] ^ b[1]);                                    \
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
    ATTR static uint8_t hapla_best_q1_##SFX(                                                       \
        uint64_t x,                                                                                \
        const uint64_t *__restrict R_act,                                                          \
        const uint8_t *__restrict act_idx,                                                         \
        int n_act,                                                                                 \
        uint32_t B,                                                                                \
        uint32_t *__restrict best_out                                                              \
    ) {                                                                                            \
        uint32_t best = B + 1;                                                                     \
        uint8_t dst = 0;                                                                           \
        int m = 0;                                                                                 \
        for (; m + 4 <= n_act; m += 4) {                                                           \
            uint32_t d0 = POP(x ^ R_act[m + 0]);                                                   \
            uint32_t d1 = POP(x ^ R_act[m + 1]);                                                   \
            uint32_t d2 = POP(x ^ R_act[m + 2]);                                                   \
            uint32_t d3 = POP(x ^ R_act[m + 3]);                                                   \
            if (d0 <= best) { best = d0; dst = act_idx[m + 0]; }                                   \
            if (d1 <= best) { best = d1; dst = act_idx[m + 1]; }                                   \
            if (d2 <= best) { best = d2; dst = act_idx[m + 2]; }                                   \
            if (d3 <= best) { best = d3; dst = act_idx[m + 3]; }                                   \
        }                                                                                          \
        for (; m < n_act; m++) {                                                                   \
            uint32_t d = POP(x ^ R_act[m]);                                                        \
            if (d <= best) { best = d; dst = act_idx[m]; }                                         \
        }                                                                                          \
        *best_out = best;                                                                          \
        return dst;                                                                                \
    }                                                                                              \
                                                                                                   \
    ATTR static uint8_t hapla_best_q2_##SFX(                                                       \
        const uint64_t *__restrict x,                                                              \
        const uint64_t *__restrict R_act,                                                          \
        const uint8_t *__restrict act_idx,                                                         \
        int n_act,                                                                                 \
        uint32_t B,                                                                                \
        uint32_t *__restrict best_out                                                              \
    ) {                                                                                            \
        uint64_t x0 = x[0], x1 = x[1];                                                             \
        uint32_t best = B + 1;                                                                     \
        uint8_t dst = 0;                                                                           \
        int m = 0;                                                                                 \
        for (; m + 2 <= n_act; m += 2) {                                                           \
            const uint64_t *__restrict r = R_act + (Py_ssize_t)m * 2;                              \
            uint32_t d0 = POP(x0 ^ r[0]) + POP(x1 ^ r[1]);                                         \
            uint32_t d1 = POP(x0 ^ r[2]) + POP(x1 ^ r[3]);                                         \
            if (d0 <= best) { best = d0; dst = act_idx[m + 0]; }                                   \
            if (d1 <= best) { best = d1; dst = act_idx[m + 1]; }                                   \
        }                                                                                          \
        for (; m < n_act; m++) {                                                                   \
            const uint64_t *__restrict r = R_act + (Py_ssize_t)m * 2;                              \
            uint32_t d = POP(x0 ^ r[0]) + POP(x1 ^ r[1]);                                          \
            if (d <= best) { best = d; dst = act_idx[m]; }                                         \
        }                                                                                          \
        *best_out = best;                                                                          \
        return dst;                                                                                \
    }                                                                                              \
                                                                                                   \
    ATTR static uint8_t hapla_best_multi_##SFX(                                                    \
        const uint64_t *__restrict x,                                                              \
        uint32_t px,                                                                               \
        const uint64_t *__restrict R_act,                                                          \
        const uint32_t *__restrict pop_R_act,                                                      \
        const uint8_t *__restrict act_idx,                                                         \
        int n_act,                                                                                 \
        Py_ssize_t Q,                                                                              \
        uint32_t B,                                                                                \
        uint32_t *__restrict best_out                                                              \
    ) {                                                                                            \
        uint32_t best = B + 1;                                                                     \
        uint8_t dst = 0;                                                                           \
        if (Q <= 4) {                                                                              \
            uint64_t x0 = x[0], x1 = x[1], x2 = x[2], x3 = Q == 4 ? x[3] : 0;                      \
            for (int m = 0; m < n_act; m++) {                                                      \
                const uint64_t *__restrict r = R_act + (Py_ssize_t)m * Q;                          \
                uint32_t d = POP(x0 ^ r[0]) + POP(x1 ^ r[1]) + POP(x2 ^ r[2]);                     \
                if (Q == 4) d += POP(x3 ^ r[3]);                                                   \
                if (d <= best) { best = d; dst = act_idx[m]; }                                     \
            }                                                                                      \
        } else {                                                                                   \
            for (int m = 0; m < n_act; m++) {                                                      \
                if (Q > 16) {                                                                      \
                    uint32_t pr = pop_R_act[m];                                                    \
                    uint32_t lb = px >= pr ? px - pr : pr - px;                                    \
                    if (lb > best) continue;                                                       \
                }                                                                                  \
                const uint64_t *__restrict r = R_act + (Py_ssize_t)m * Q;                          \
                uint32_t d = 0;                                                                    \
                Py_ssize_t q = 0;                                                                  \
                for (; q + 4 <= Q; q += 4) {                                                       \
                    d += POP(x[q + 0] ^ r[q + 0]) + POP(x[q + 1] ^ r[q + 1])                       \
                       + POP(x[q + 2] ^ r[q + 2]) + POP(x[q + 3] ^ r[q + 3]);                      \
                    if (d > best) break;                                                           \
                }                                                                                  \
                if (d <= best) {                                                                   \
                    for (; q < Q; q++) d += POP(x[q] ^ r[q]);                                      \
                }                                                                                  \
                if (d <= best) { best = d; dst = act_idx[m]; }                                     \
            }                                                                                      \
        }                                                                                          \
        *best_out = best;                                                                          \
        return dst;                                                                                \
    }                                                                                              \
                                                                                                   \
    ATTR static Py_ssize_t hapla_scan_chg1_q1_##SFX(                                               \
        const uint64_t *__restrict X0,                                                             \
        uint32_t *__restrict d_vec,                                                                \
        const uint8_t *__restrict z,                                                               \
        uint32_t *__restrict hit_idx,                                                              \
        Py_ssize_t U,                                                                              \
        uint64_t r0,                                                                               \
        uint8_t k0,                                                                                \
        int is_max                                                                                 \
    ) {                                                                                            \
        Py_ssize_t n_hit = 0, i = 0;                                                               \
        if (is_max) {                                                                              \
            for (; i + 4 <= U; i += 4) {                                                           \
                uint32_t d0 = POP(X0[i + 0] ^ r0);                                                 \
                uint32_t d1 = POP(X0[i + 1] ^ r0);                                                 \
                uint32_t d2 = POP(X0[i + 2] ^ r0);                                                 \
                uint32_t d3 = POP(X0[i + 3] ^ r0);                                                 \
                if (d0 <= d_vec[i + 0] && z[i + 0] != k0) {                                        \
                    d_vec[i + 0] = d0; hit_idx[n_hit++] = (uint32_t)(i + 0);                       \
                }                                                                                  \
                if (d1 <= d_vec[i + 1] && z[i + 1] != k0) {                                        \
                    d_vec[i + 1] = d1; hit_idx[n_hit++] = (uint32_t)(i + 1);                       \
                }                                                                                  \
                if (d2 <= d_vec[i + 2] && z[i + 2] != k0) {                                        \
                    d_vec[i + 2] = d2; hit_idx[n_hit++] = (uint32_t)(i + 2);                       \
                }                                                                                  \
                if (d3 <= d_vec[i + 3] && z[i + 3] != k0) {                                        \
                    d_vec[i + 3] = d3; hit_idx[n_hit++] = (uint32_t)(i + 3);                       \
                }                                                                                  \
            }                                                                                      \
            for (; i < U; i++) {                                                                   \
                uint32_t d = POP(X0[i] ^ r0);                                                      \
                if (d <= d_vec[i] && z[i] != k0) {                                                 \
                    d_vec[i] = d; hit_idx[n_hit++] = (uint32_t)i;                                  \
                }                                                                                  \
            }                                                                                      \
        } else {                                                                                   \
            for (; i < U; i++) {                                                                   \
                uint32_t d = POP(X0[i] ^ r0), bi = d_vec[i];                                       \
                if (d < bi || (d == bi && k0 > z[i])) {                                            \
                    d_vec[i] = d; hit_idx[n_hit++] = (uint32_t)i;                                  \
                }                                                                                  \
            }                                                                                      \
        }                                                                                          \
        return n_hit;                                                                              \
    }                                                                                              \
                                                                                                   \
    ATTR static Py_ssize_t hapla_scan_chg_q1_##SFX(                                                \
        const uint64_t *__restrict X0,                                                             \
        uint32_t *__restrict d_vec,                                                                \
        const uint8_t *__restrict z,                                                               \
        const uint64_t *__restrict R_chg,                                                          \
        const uint8_t *__restrict c_idx,                                                           \
        int changed,                                                                               \
        uint32_t *__restrict hit_idx,                                                              \
        uint8_t *__restrict hit_dst,                                                               \
        Py_ssize_t U                                                                               \
    ) {                                                                                            \
        Py_ssize_t n_hit = 0;                                                                      \
        for (Py_ssize_t i = 0; i < U; i++) {                                                       \
            uint64_t x = X0[i];                                                                    \
            uint32_t best = d_vec[i];                                                              \
            uint8_t old = z[i], dst = old;                                                         \
            for (int m = 0; m < changed; m++) {                                                    \
                uint32_t d = POP(x ^ R_chg[m]);                                                    \
                uint8_t k = c_idx[m];                                                              \
                if (d < best || (d == best && k > dst)) { best = d; dst = k; }                     \
            }                                                                                      \
            if (dst != old) {                                                                      \
                d_vec[i] = best;                                                                   \
                hit_idx[n_hit] = (uint32_t)i;                                                      \
                hit_dst[n_hit] = dst;                                                              \
                n_hit++;                                                                           \
            }                                                                                      \
        }                                                                                          \
        return n_hit;                                                                              \
    }                                                                                              \
                                                                                                   \
    ATTR static Py_ssize_t hapla_scan_chg1_q2_##SFX(                                               \
        const uint64_t *__restrict X,                                                              \
        uint32_t *__restrict d_vec,                                                                \
        const uint8_t *__restrict z,                                                               \
        const uint64_t *__restrict r0,                                                             \
        uint8_t k0,                                                                                \
        int is_max,                                                                                \
        uint32_t *__restrict hit_idx,                                                              \
        Py_ssize_t U                                                                               \
    ) {                                                                                            \
        Py_ssize_t n_hit = 0;                                                                      \
        uint64_t a0 = r0[0], a1 = r0[1];                                                           \
        for (Py_ssize_t i = 0; i < U; i++) {                                                       \
            const uint64_t *__restrict xi = X + i * 2;                                             \
            uint32_t d = POP(xi[0] ^ a0) + POP(xi[1] ^ a1), bi = d_vec[i];                         \
            if (is_max ? (d <= bi && z[i] != k0) : (d < bi || (d == bi && k0 > z[i]))) {           \
                d_vec[i] = d; hit_idx[n_hit++] = (uint32_t)i;                                      \
            }                                                                                      \
        }                                                                                          \
        return n_hit;                                                                              \
    }                                                                                              \
                                                                                                   \
    ATTR static Py_ssize_t hapla_scan_chg_q2_##SFX(                                                \
        const uint64_t *__restrict X,                                                              \
        uint32_t *__restrict d_vec,                                                                \
        const uint8_t *__restrict z,                                                               \
        const uint64_t *__restrict R_chg,                                                          \
        const uint8_t *__restrict c_idx,                                                           \
        int changed,                                                                               \
        uint32_t *__restrict hit_idx,                                                              \
        uint8_t *__restrict hit_dst,                                                               \
        Py_ssize_t U                                                                               \
    ) {                                                                                            \
        Py_ssize_t n_hit = 0;                                                                      \
        for (Py_ssize_t i = 0; i < U; i++) {                                                       \
            uint64_t x0 = X[i * 2], x1 = X[i * 2 + 1];                                             \
            uint32_t best = d_vec[i];                                                              \
            uint8_t old = z[i], dst = old;                                                         \
            for (int m = 0; m < changed; m++) {                                                    \
                const uint64_t *__restrict r = R_chg + (Py_ssize_t)m * 2;                          \
                uint32_t d = POP(x0 ^ r[0]) + POP(x1 ^ r[1]);                                      \
                uint8_t k = c_idx[m];                                                              \
                if (d < best || (d == best && k > dst)) { best = d; dst = k; }                     \
            }                                                                                      \
            if (dst != old) {                                                                      \
                d_vec[i] = best;                                                                   \
                hit_idx[n_hit] = (uint32_t)i;                                                      \
                hit_dst[n_hit] = dst;                                                              \
                n_hit++;                                                                           \
            }                                                                                      \
        }                                                                                          \
        return n_hit;                                                                              \
    }                                                                                              \
                                                                                                   \
    ATTR static Py_ssize_t hapla_scan_chg1_multi_##SFX(                                            \
        const uint64_t *__restrict X,                                                              \
        const uint32_t *__restrict pop_X,                                                          \
        uint32_t *__restrict d_vec,                                                                \
        const uint8_t *__restrict z,                                                               \
        const uint64_t *__restrict r0,                                                             \
        uint32_t pr0,                                                                              \
        uint8_t k0,                                                                                \
        int is_max,                                                                                \
        uint32_t *__restrict hit_idx,                                                              \
        Py_ssize_t U,                                                                              \
        Py_ssize_t Q                                                                               \
    ) {                                                                                            \
        Py_ssize_t n_hit = 0;                                                                      \
        for (Py_ssize_t i = 0; i < U; i++) {                                                       \
            uint32_t bi = d_vec[i];                                                                \
            if (Q > 16) {                                                                          \
                uint32_t px = pop_X[i];                                                            \
                uint32_t lb = px >= pr0 ? px - pr0 : pr0 - px;                                     \
                if (lb > bi) continue;                                                             \
            }                                                                                      \
            const uint64_t *__restrict xi = X + i * Q;                                             \
            uint32_t d = 0;                                                                        \
            Py_ssize_t q = 0;                                                                      \
            for (; q + 4 <= Q; q += 4) {                                                           \
                d += POP(xi[q + 0] ^ r0[q + 0]) + POP(xi[q + 1] ^ r0[q + 1])                       \
                   + POP(xi[q + 2] ^ r0[q + 2]) + POP(xi[q + 3] ^ r0[q + 3]);                      \
                if (d > bi) break;                                                                 \
            }                                                                                      \
            if (d <= bi) {                                                                         \
                for (; q < Q; q++) d += POP(xi[q] ^ r0[q]);                                        \
            }                                                                                      \
            if (is_max ? (d <= bi && z[i] != k0) : (d < bi || (d == bi && k0 > z[i]))) {           \
                d_vec[i] = d; hit_idx[n_hit++] = (uint32_t)i;                                      \
            }                                                                                      \
        }                                                                                          \
        return n_hit;                                                                              \
    }                                                                                              \
                                                                                                   \
    ATTR static Py_ssize_t hapla_scan_chg_multi_##SFX(                                             \
        const uint64_t *__restrict X,                                                              \
        const uint32_t *__restrict pop_X,                                                          \
        uint32_t *__restrict d_vec,                                                                \
        const uint8_t *__restrict z,                                                               \
        const uint64_t *__restrict R_chg,                                                          \
        const uint32_t *__restrict pop_R_chg,                                                      \
        const uint8_t *__restrict c_idx,                                                           \
        int changed,                                                                               \
        uint32_t *__restrict hit_idx,                                                              \
        uint8_t *__restrict hit_dst,                                                               \
        Py_ssize_t U,                                                                              \
        Py_ssize_t Q                                                                               \
    ) {                                                                                            \
        Py_ssize_t n_hit = 0;                                                                      \
        for (Py_ssize_t i = 0; i < U; i++) {                                                       \
            uint32_t best = d_vec[i];                                                              \
            uint32_t px = Q > 16 ? pop_X[i] : 0;                                                   \
            uint8_t old = z[i], dst = old;                                                         \
            const uint64_t *__restrict xi = X + i * Q;                                             \
            for (int m = 0; m < changed; m++) {                                                    \
                uint8_t k = c_idx[m];                                                              \
                if (Q > 16) {                                                                      \
                    uint32_t pr = pop_R_chg[m];                                                    \
                    uint32_t lb = px >= pr ? px - pr : pr - px;                                    \
                    if (lb > best || (lb == best && k <= dst)) continue;                           \
                }                                                                                  \
                const uint64_t *__restrict r = R_chg + (Py_ssize_t)m * Q;                          \
                uint32_t d = 0;                                                                    \
                Py_ssize_t q = 0;                                                                  \
                for (; q + 4 <= Q; q += 4) {                                                       \
                    d += POP(xi[q + 0] ^ r[q + 0]) + POP(xi[q + 1] ^ r[q + 1])                     \
                       + POP(xi[q + 2] ^ r[q + 2]) + POP(xi[q + 3] ^ r[q + 3]);                    \
                    if (d > best) break;                                                           \
                }                                                                                  \
                if (d <= best) {                                                                   \
                    for (; q < Q; q++) d += POP(xi[q] ^ r[q]);                                     \
                }                                                                                  \
                if (d < best || (d == best && k > dst)) { best = d; dst = k; }                     \
            }                                                                                      \
            if (dst != old) {                                                                      \
                d_vec[i] = best;                                                                   \
                hit_idx[n_hit] = (uint32_t)i;                                                      \
                hit_dst[n_hit] = dst;                                                              \
                n_hit++;                                                                           \
            }                                                                                      \
        }                                                                                          \
        return n_hit;                                                                              \
    }                                                                                              \
                                                                                                   \
    ATTR static void hapla_pop_rows_##SFX(                                                         \
        const uint64_t *__restrict X,                                                              \
        uint32_t *__restrict pop_X,                                                                \
        Py_ssize_t U,                                                                              \
        Py_ssize_t Q                                                                               \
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
    ATTR static void hapla_best_tri_##SFX(                                                         \
        const uint64_t *__restrict X,                                                              \
        const uint32_t *__restrict pts,                                                            \
        const uint32_t *__restrict d0s,                                                            \
        Py_ssize_t n_pts,                                                                          \
        const uint64_t *__restrict r_ref,                                                          \
        const uint64_t *__restrict R_act,                                                          \
        const uint8_t *__restrict act_idx,                                                         \
        int n_act,                                                                                 \
        int skip_k,                                                                                \
        Py_ssize_t Q,                                                                              \
        uint32_t B,                                                                                \
        uint32_t *__restrict d_vec,                                                                \
        uint8_t *__restrict out_dst                                                                \
    ) {                                                                                            \
        uint64_t keys[256];                                                                        \
        uint32_t cc_ord[256];                                                                      \
        uint8_t ord_m[256];                                                                        \
        uint8_t k_ord[256];                                                                        \
        for (int m = 0; m < n_act; m++) {                                                          \
            uint32_t cc = hapla_dist_words_##SFX(r_ref, R_act + (Py_ssize_t)m * Q, Q);             \
            keys[m] = ((uint64_t)cc << 8) | (uint64_t)m;                                           \
        }                                                                                          \
        int gap = 1;                                                                               \
        while (gap < n_act / 3) gap = gap * 3 + 1;                                                 \
        while (gap >= 1) {                                                                         \
            for (int i = gap; i < n_act; i++) {                                                    \
                uint64_t kv = keys[i];                                                             \
                int j = i;                                                                         \
                while (j >= gap && keys[j - gap] > kv) {                                           \
                    keys[j] = keys[j - gap];                                                       \
                    j -= gap;                                                                      \
                }                                                                                  \
                keys[j] = kv;                                                                      \
            }                                                                                      \
            gap /= 3;                                                                              \
        }                                                                                          \
        for (int m = 0; m < n_act; m++) {                                                          \
            uint8_t om = (uint8_t)(keys[m] & 255u);                                                \
            cc_ord[m] = (uint32_t)(keys[m] >> 8);                                                  \
            ord_m[m] = om;                                                                         \
            k_ord[m] = act_idx[om];                                                                \
        }                                                                                          \
        if (Q == 1) {                                                                              \
            uint64_t R_ord[256];                                                                   \
            for (int m = 0; m < n_act; m++) R_ord[m] = R_act[ord_m[m]];                            \
            for (Py_ssize_t t = 0; t < n_pts; t++) {                                               \
                Py_ssize_t idx = (Py_ssize_t)pts[t];                                               \
                uint64_t xi = X[idx];                                                              \
                uint32_t d0 = d0s[t];                                                              \
                uint32_t best = skip_k >= 0 ? d0 : (B + 1);                                        \
                uint8_t dst = skip_k >= 0 ? (uint8_t)skip_k : 0;                                   \
                for (int m = 0; m < n_act; m++) {                                                  \
                    uint32_t cc_m = cc_ord[m];                                                     \
                    if (cc_m > d0 && (cc_m - d0) > best) break;                                    \
                    uint8_t k = k_ord[m];                                                          \
                    if ((int)k == skip_k) continue;                                                \
                    uint32_t lb = cc_m >= d0 ? cc_m - d0 : d0 - cc_m;                              \
                    if (lb > best || (lb == best && k <= dst)) continue;                           \
                    uint32_t d = POP(xi ^ R_ord[m]);                                               \
                    if (d < best || (d == best && k > dst)) { best = d; dst = k; }                 \
                }                                                                                  \
                d_vec[idx] = best;                                                                 \
                out_dst[t] = dst;                                                                  \
            }                                                                                      \
        } else {                                                                                   \
            for (Py_ssize_t t = 0; t < n_pts; t++) {                                               \
                Py_ssize_t idx = (Py_ssize_t)pts[t];                                               \
                const uint64_t *xi = X + idx * Q;                                                  \
                uint32_t d0 = d0s[t];                                                              \
                uint32_t best = skip_k >= 0 ? d0 : (B + 1);                                        \
                uint8_t dst = skip_k >= 0 ? (uint8_t)skip_k : 0;                                   \
                for (int m = 0; m < n_act; m++) {                                                  \
                    uint32_t cc_m = cc_ord[m];                                                     \
                    if (cc_m > d0 && (cc_m - d0) > best) break;                                    \
                    uint8_t k = k_ord[m];                                                          \
                    if ((int)k == skip_k) continue;                                                \
                    uint32_t lb = cc_m >= d0 ? cc_m - d0 : d0 - cc_m;                              \
                    if (lb > best || (lb == best && k <= dst)) continue;                           \
                    const uint64_t *r_m = R_act + (Py_ssize_t)ord_m[m] * Q;                        \
                    uint32_t d = hapla_dist_lim_##SFX(xi, r_m, Q, best);                           \
                    if (d < best || (d == best && k > dst)) { best = d; dst = k; }                 \
                }                                                                                  \
                d_vec[idx] = best;                                                                 \
                out_dst[t] = dst;                                                                  \
            }                                                                                      \
        }                                                                                          \
    }                                                                                              \
                                                                                                   \
    ATTR static Py_ssize_t hapla_scan_chg_tri_##SFX(                                               \
        const uint64_t *__restrict X,                                                              \
        uint32_t *__restrict d_vec,                                                                \
        const uint32_t *__restrict head,                                                           \
        const uint32_t *__restrict next_u,                                                         \
        const uint64_t *__restrict R,                                                              \
        const uint64_t *__restrict R_chg,                                                          \
        const uint8_t *__restrict act_idx,                                                         \
        int n_act,                                                                                 \
        const uint8_t *__restrict c_idx,                                                           \
        int changed,                                                                               \
        uint32_t *__restrict rad,                                                                  \
        uint32_t *__restrict hit_idx,                                                              \
        uint8_t *__restrict hit_dst,                                                               \
        Py_ssize_t Q                                                                               \
    ) {                                                                                            \
        Py_ssize_t n_hit = 0;                                                                      \
        uint8_t cand_m[256];                                                                       \
        uint8_t cand_k[256];                                                                       \
        uint32_t cand_dc[256];                                                                     \
        for (int a = 0; a < n_act; a++) {                                                          \
            uint8_t c = act_idx[a];                                                                \
            uint32_t cur = head[c];                                                                \
            if (cur == 0xFFFFFFFFu) continue;                                                      \
            const uint64_t *rc = R + (Py_ssize_t)c * Q;                                            \
            uint64_t rmax2 = (uint64_t)rad[c] << 1;                                                \
            int n_cand = 0;                                                                        \
            uint32_t min_dc = 0xFFFFFFFFu;                                                         \
            for (int m = 0; m < changed; m++) {                                                    \
                uint8_t k = c_idx[m];                                                              \
                if (k == c) continue;                                                              \
                uint32_t dc = hapla_dist_words_##SFX(rc, R_chg + (Py_ssize_t)m * Q, Q);            \
                if ((uint64_t)dc > rmax2 || ((uint64_t)dc == rmax2 && k < c)) continue;            \
                cand_m[n_cand] = (uint8_t)m;                                                       \
                cand_k[n_cand] = k;                                                                \
                cand_dc[n_cand] = dc;                                                              \
                if (dc < min_dc) min_dc = dc;                                                      \
                n_cand++;                                                                          \
            }                                                                                      \
            if (n_cand == 0) continue;                                                             \
            uint32_t new_rad = 0;                                                                  \
            if (n_cand == 1) {                                                                     \
                uint8_t k0 = cand_k[0];                                                            \
                uint32_t dc0 = cand_dc[0];                                                         \
                const uint64_t *r0 = R_chg + (Py_ssize_t)cand_m[0] * Q;                            \
                if (Q == 1) {                                                                      \
                    uint64_t r0w = r0[0];                                                          \
                    while (cur != 0xFFFFFFFFu) {                                                   \
                        uint32_t bi = d_vec[cur];                                                  \
                        uint64_t bi2 = (uint64_t)bi << 1;                                          \
                        if (bi2 > (uint64_t)dc0 || (bi2 == (uint64_t)dc0 && k0 > c)) {             \
                            uint32_t d = POP(X[cur] ^ r0w);                                        \
                            if (d < bi || (d == bi && k0 > c)) {                                   \
                                d_vec[cur] = d;                                                    \
                                hit_idx[n_hit] = cur;                                              \
                                hit_dst[n_hit] = k0;                                               \
                                n_hit++;                                                           \
                                cur = next_u[cur];                                                 \
                                continue;                                                          \
                            }                                                                      \
                        }                                                                          \
                        if (bi > new_rad) new_rad = bi;                                            \
                        cur = next_u[cur];                                                         \
                    }                                                                              \
                } else {                                                                           \
                    while (cur != 0xFFFFFFFFu) {                                                   \
                        uint32_t bi = d_vec[cur];                                                  \
                        uint64_t bi2 = (uint64_t)bi << 1;                                          \
                        if (bi2 > (uint64_t)dc0 || (bi2 == (uint64_t)dc0 && k0 > c)) {             \
                            uint32_t d = hapla_dist_lim_##SFX(X + (Py_ssize_t)cur * Q, r0, Q, bi); \
                            if (d < bi || (d == bi && k0 > c)) {                                   \
                                d_vec[cur] = d;                                                    \
                                hit_idx[n_hit] = cur;                                              \
                                hit_dst[n_hit] = k0;                                               \
                                n_hit++;                                                           \
                                cur = next_u[cur];                                                 \
                                continue;                                                          \
                            }                                                                      \
                        }                                                                          \
                        if (bi > new_rad) new_rad = bi;                                            \
                        cur = next_u[cur];                                                         \
                    }                                                                              \
                }                                                                                  \
            } else if (Q == 1) {                                                                   \
                uint64_t cand_r[256];                                                              \
                for (int m = 0; m < n_cand; m++) cand_r[m] = R_chg[cand_m[m]];                     \
                while (cur != 0xFFFFFFFFu) {                                                       \
                    uint32_t bi = d_vec[cur];                                                      \
                    if (((uint64_t)bi << 1) < (uint64_t)min_dc) {                                  \
                        if (bi > new_rad) new_rad = bi;                                            \
                        cur = next_u[cur];                                                         \
                        continue;                                                                  \
                    }                                                                              \
                    uint64_t xi = X[cur];                                                          \
                    uint32_t best = bi;                                                            \
                    uint8_t dst = c;                                                               \
                    for (int m = 0; m < n_cand; m++) {                                             \
                        uint32_t dc = cand_dc[m];                                                  \
                        uint8_t k = cand_k[m];                                                     \
                        uint32_t lb = dc >= bi ? dc - bi : bi - dc;                                \
                        if (lb > best || (lb == best && k <= dst)) continue;                       \
                        uint32_t d = POP(xi ^ cand_r[m]);                                          \
                        if (d < best || (d == best && k > dst)) { best = d; dst = k; }             \
                    }                                                                              \
                    if (dst != c) {                                                                \
                        d_vec[cur] = best;                                                         \
                        hit_idx[n_hit] = cur;                                                      \
                        hit_dst[n_hit] = dst;                                                      \
                        n_hit++;                                                                   \
                    } else if (bi > new_rad) {                                                     \
                        new_rad = bi;                                                              \
                    }                                                                              \
                    cur = next_u[cur];                                                             \
                }                                                                                  \
            } else {                                                                               \
                while (cur != 0xFFFFFFFFu) {                                                       \
                    uint32_t bi = d_vec[cur];                                                      \
                    if (((uint64_t)bi << 1) < (uint64_t)min_dc) {                                  \
                        if (bi > new_rad) new_rad = bi;                                            \
                        cur = next_u[cur];                                                         \
                        continue;                                                                  \
                    }                                                                              \
                    const uint64_t *xi = X + (Py_ssize_t)cur * Q;                                  \
                    uint32_t best = bi;                                                            \
                    uint8_t dst = c;                                                               \
                    for (int m = 0; m < n_cand; m++) {                                             \
                        uint32_t dc = cand_dc[m];                                                  \
                        uint8_t k = cand_k[m];                                                     \
                        uint32_t lb = dc >= bi ? dc - bi : bi - dc;                                \
                        if (lb > best || (lb == best && k <= dst)) continue;                       \
                        const uint64_t *r_m = R_chg + (Py_ssize_t)cand_m[m] * Q;                   \
                        uint32_t d = hapla_dist_lim_##SFX(xi, r_m, Q, best);                       \
                        if (d < best || (d == best && k > dst)) { best = d; dst = k; }             \
                    }                                                                              \
                    if (dst != c) {                                                                \
                        d_vec[cur] = best;                                                         \
                        hit_idx[n_hit] = cur;                                                      \
                        hit_dst[n_hit] = dst;                                                      \
                        n_hit++;                                                                   \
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

    static inline uint64_t hapla_median_word(
        const uint32_t *__restrict crow,
        Py_ssize_t bits,
        uint32_t half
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
        #else
        for (; j + 8 <= bits; j += 8) {
            uint64_t b =
                ((uint64_t)(crow[j + 0] > half)) |
                ((uint64_t)(crow[j + 1] > half) << 1) |
                ((uint64_t)(crow[j + 2] > half) << 2) |
                ((uint64_t)(crow[j + 3] > half) << 3) |
                ((uint64_t)(crow[j + 4] > half) << 4) |
                ((uint64_t)(crow[j + 5] > half) << 5) |
                ((uint64_t)(crow[j + 6] > half) << 6) |
                ((uint64_t)(crow[j + 7] > half) << 7);
            word |= b << j;
        }
        #endif
        for (; j < bits; j++) {
            word |= ((uint64_t)(crow[j] > half)) << j;
        }
        return word;
    }

    #if HAPLA_X86_DISPATCH
    HAPLA_DEF_KERNELS(sw, , hapla_popcount_sw)
    HAPLA_DEF_KERNELS(hw, __attribute__((target("popcnt"))), (unsigned)__builtin_popcountll)

    static inline uint32_t hapla_dist_words(const uint64_t *a, const uint64_t *b, Py_ssize_t Q) {
        return hapla_use_popcnt() ? hapla_dist_words_hw(a, b, Q) : hapla_dist_words_sw(a, b, Q);
    }
    static inline uint8_t hapla_best_q1(
        uint64_t x, const uint64_t *R_act, const uint8_t *act_idx,
        int n_act, uint32_t B, uint32_t *best_out
    ) {
        return hapla_use_popcnt()
            ? hapla_best_q1_hw(x, R_act, act_idx, n_act, B, best_out)
            : hapla_best_q1_sw(x, R_act, act_idx, n_act, B, best_out);
    }
    static inline uint8_t hapla_best_q2(
        const uint64_t *x, const uint64_t *R_act, const uint8_t *act_idx,
        int n_act, uint32_t B, uint32_t *best_out
    ) {
        return hapla_use_popcnt()
            ? hapla_best_q2_hw(x, R_act, act_idx, n_act, B, best_out)
            : hapla_best_q2_sw(x, R_act, act_idx, n_act, B, best_out);
    }
    static inline uint8_t hapla_best_multi(
        const uint64_t *x, uint32_t px, const uint64_t *R_act, const uint32_t *pop_R_act,
        const uint8_t *act_idx, int n_act, Py_ssize_t Q, uint32_t B, uint32_t *best_out
    ) {
        return hapla_use_popcnt()
            ? hapla_best_multi_hw(x, px, R_act, pop_R_act, act_idx, n_act, Q, B, best_out)
            : hapla_best_multi_sw(x, px, R_act, pop_R_act, act_idx, n_act, Q, B, best_out);
    }
    static inline Py_ssize_t hapla_scan_chg1_q1(
        const uint64_t *X0, uint32_t *d_vec, const uint8_t *z,
        uint32_t *hit_idx, Py_ssize_t U, uint64_t r0, uint8_t k0, int is_max
    ) {
        return hapla_use_popcnt()
            ? hapla_scan_chg1_q1_hw(X0, d_vec, z, hit_idx, U, r0, k0, is_max)
            : hapla_scan_chg1_q1_sw(X0, d_vec, z, hit_idx, U, r0, k0, is_max);
    }
    static inline Py_ssize_t hapla_scan_chg_q1(
        const uint64_t *X0, uint32_t *d_vec, const uint8_t *z,
        const uint64_t *R_chg, const uint8_t *c_idx, int changed,
        uint32_t *hit_idx, uint8_t *hit_dst, Py_ssize_t U
    ) {
        return hapla_use_popcnt()
            ? hapla_scan_chg_q1_hw(X0, d_vec, z, R_chg, c_idx, changed, hit_idx, hit_dst, U)
            : hapla_scan_chg_q1_sw(X0, d_vec, z, R_chg, c_idx, changed, hit_idx, hit_dst, U);
    }
    static inline Py_ssize_t hapla_scan_chg1_q2(
        const uint64_t *X, uint32_t *d_vec, const uint8_t *z,
        const uint64_t *r0, uint8_t k0, int is_max, uint32_t *hit_idx, Py_ssize_t U
    ) {
        return hapla_use_popcnt()
            ? hapla_scan_chg1_q2_hw(X, d_vec, z, r0, k0, is_max, hit_idx, U)
            : hapla_scan_chg1_q2_sw(X, d_vec, z, r0, k0, is_max, hit_idx, U);
    }
    static inline Py_ssize_t hapla_scan_chg_q2(
        const uint64_t *X, uint32_t *d_vec, const uint8_t *z,
        const uint64_t *R_chg, const uint8_t *c_idx, int changed,
        uint32_t *hit_idx, uint8_t *hit_dst, Py_ssize_t U
    ) {
        return hapla_use_popcnt()
            ? hapla_scan_chg_q2_hw(X, d_vec, z, R_chg, c_idx, changed, hit_idx, hit_dst, U)
            : hapla_scan_chg_q2_sw(X, d_vec, z, R_chg, c_idx, changed, hit_idx, hit_dst, U);
    }
    static inline Py_ssize_t hapla_scan_chg1_multi(
        const uint64_t *X, const uint32_t *pop_X, uint32_t *d_vec, const uint8_t *z,
        const uint64_t *r0, uint32_t pr0, uint8_t k0, int is_max,
        uint32_t *hit_idx, Py_ssize_t U, Py_ssize_t Q
    ) {
        return hapla_use_popcnt()
            ? hapla_scan_chg1_multi_hw(X, pop_X, d_vec, z, r0, pr0, k0, is_max, hit_idx, U, Q)
            : hapla_scan_chg1_multi_sw(X, pop_X, d_vec, z, r0, pr0, k0, is_max, hit_idx, U, Q);
    }
    static inline Py_ssize_t hapla_scan_chg_multi(
        const uint64_t *X, const uint32_t *pop_X, uint32_t *d_vec, const uint8_t *z,
        const uint64_t *R_chg, const uint32_t *pop_R_chg, const uint8_t *c_idx, int changed,
        uint32_t *hit_idx, uint8_t *hit_dst, Py_ssize_t U, Py_ssize_t Q
    ) {
        return hapla_use_popcnt()
            ? hapla_scan_chg_multi_hw(
                X, pop_X, d_vec, z, R_chg, pop_R_chg, c_idx, changed, hit_idx, hit_dst, U, Q
            )
            : hapla_scan_chg_multi_sw(
                X, pop_X, d_vec, z, R_chg, pop_R_chg, c_idx, changed, hit_idx, hit_dst, U, Q
            );
    }
    static inline void hapla_pop_rows(
        const uint64_t *X, uint32_t *pop_X, Py_ssize_t U, Py_ssize_t Q
    ) {
        if (hapla_use_popcnt()) hapla_pop_rows_hw(X, pop_X, U, Q);
        else hapla_pop_rows_sw(X, pop_X, U, Q);
    }
    static inline void hapla_best_tri(
        const uint64_t *X, const uint32_t *pts, const uint32_t *d0s, Py_ssize_t n_pts,
        const uint64_t *r_ref, const uint64_t *R_act, const uint8_t *act_idx,
        int n_act, int skip_k, Py_ssize_t Q, uint32_t B, uint32_t *out_best, uint8_t *out_dst
    ) {
        if (hapla_use_popcnt())
            hapla_best_tri_hw(
                X, pts, d0s, n_pts, r_ref, R_act, act_idx, n_act, skip_k, Q, B, out_best, out_dst
            );
        else
            hapla_best_tri_sw(
                X, pts, d0s, n_pts, r_ref, R_act, act_idx, n_act, skip_k, Q, B, out_best, out_dst
            );
    }
    static inline Py_ssize_t hapla_scan_chg_tri(
        const uint64_t *X, uint32_t *d_vec, const uint32_t *head, const uint32_t *next_u,
        const uint64_t *R, const uint64_t *R_chg, const uint8_t *act_idx, int n_act,
        const uint8_t *c_idx, int changed, uint32_t *rad, uint32_t *hit_idx, uint8_t *hit_dst,
        Py_ssize_t Q
    ) {
        return hapla_use_popcnt()
            ? hapla_scan_chg_tri_hw(
                X, d_vec, head, next_u, R, R_chg, act_idx, n_act, c_idx, changed, rad,
                hit_idx, hit_dst, Q
            )
            : hapla_scan_chg_tri_sw(
                X, d_vec, head, next_u, R, R_chg, act_idx, n_act, c_idx, changed, rad,
                hit_idx, hit_dst, Q
            );
    }
    #else
    HAPLA_DEF_KERNELS(nat, , (unsigned)__builtin_popcountll)

    static inline uint32_t hapla_dist_words(const uint64_t *a, const uint64_t *b, Py_ssize_t Q) {
        return hapla_dist_words_nat(a, b, Q);
    }
    static inline uint8_t hapla_best_q1(
        uint64_t x, const uint64_t *R_act, const uint8_t *act_idx,
        int n_act, uint32_t B, uint32_t *best_out
    ) {
        return hapla_best_q1_nat(x, R_act, act_idx, n_act, B, best_out);
    }
    static inline uint8_t hapla_best_q2(
        const uint64_t *x, const uint64_t *R_act, const uint8_t *act_idx,
        int n_act, uint32_t B, uint32_t *best_out
    ) {
        return hapla_best_q2_nat(x, R_act, act_idx, n_act, B, best_out);
    }
    static inline uint8_t hapla_best_multi(
        const uint64_t *x, uint32_t px, const uint64_t *R_act, const uint32_t *pop_R_act,
        const uint8_t *act_idx, int n_act, Py_ssize_t Q, uint32_t B, uint32_t *best_out
    ) {
        return hapla_best_multi_nat(x, px, R_act, pop_R_act, act_idx, n_act, Q, B, best_out);
    }
    static inline Py_ssize_t hapla_scan_chg1_q1(
        const uint64_t *X0, uint32_t *d_vec, const uint8_t *z,
        uint32_t *hit_idx, Py_ssize_t U, uint64_t r0, uint8_t k0, int is_max
    ) {
        return hapla_scan_chg1_q1_nat(X0, d_vec, z, hit_idx, U, r0, k0, is_max);
    }
    static inline Py_ssize_t hapla_scan_chg_q1(
        const uint64_t *X0, uint32_t *d_vec, const uint8_t *z,
        const uint64_t *R_chg, const uint8_t *c_idx, int changed,
        uint32_t *hit_idx, uint8_t *hit_dst, Py_ssize_t U
    ) {
        return hapla_scan_chg_q1_nat(X0, d_vec, z, R_chg, c_idx, changed, hit_idx, hit_dst, U);
    }
    static inline Py_ssize_t hapla_scan_chg1_q2(
        const uint64_t *X, uint32_t *d_vec, const uint8_t *z,
        const uint64_t *r0, uint8_t k0, int is_max, uint32_t *hit_idx, Py_ssize_t U
    ) {
        return hapla_scan_chg1_q2_nat(X, d_vec, z, r0, k0, is_max, hit_idx, U);
    }
    static inline Py_ssize_t hapla_scan_chg_q2(
        const uint64_t *X, uint32_t *d_vec, const uint8_t *z,
        const uint64_t *R_chg, const uint8_t *c_idx, int changed,
        uint32_t *hit_idx, uint8_t *hit_dst, Py_ssize_t U
    ) {
        return hapla_scan_chg_q2_nat(X, d_vec, z, R_chg, c_idx, changed, hit_idx, hit_dst, U);
    }
    static inline Py_ssize_t hapla_scan_chg1_multi(
        const uint64_t *X, const uint32_t *pop_X, uint32_t *d_vec, const uint8_t *z,
        const uint64_t *r0, uint32_t pr0, uint8_t k0, int is_max,
        uint32_t *hit_idx, Py_ssize_t U, Py_ssize_t Q
    ) {
        return hapla_scan_chg1_multi_nat(X, pop_X, d_vec, z, r0, pr0, k0, is_max, hit_idx, U, Q);
    }
    static inline Py_ssize_t hapla_scan_chg_multi(
        const uint64_t *X, const uint32_t *pop_X, uint32_t *d_vec, const uint8_t *z,
        const uint64_t *R_chg, const uint32_t *pop_R_chg, const uint8_t *c_idx, int changed,
        uint32_t *hit_idx, uint8_t *hit_dst, Py_ssize_t U, Py_ssize_t Q
    ) {
        return hapla_scan_chg_multi_nat(
            X, pop_X, d_vec, z, R_chg, pop_R_chg, c_idx, changed, hit_idx, hit_dst, U, Q
        );
    }
    static inline void hapla_pop_rows(
        const uint64_t *X, uint32_t *pop_X, Py_ssize_t U, Py_ssize_t Q
    ) {
        hapla_pop_rows_nat(X, pop_X, U, Q);
    }
    static inline void hapla_best_tri(
        const uint64_t *X, const uint32_t *pts, const uint32_t *d0s, Py_ssize_t n_pts,
        const uint64_t *r_ref, const uint64_t *R_act, const uint8_t *act_idx,
        int n_act, int skip_k, Py_ssize_t Q, uint32_t B, uint32_t *out_best, uint8_t *out_dst
    ) {
        hapla_best_tri_nat(
            X, pts, d0s, n_pts, r_ref, R_act, act_idx, n_act, skip_k, Q, B, out_best, out_dst
        );
    }
    static inline Py_ssize_t hapla_scan_chg_tri(
        const uint64_t *X, uint32_t *d_vec, const uint32_t *head, const uint32_t *next_u,
        const uint64_t *R, const uint64_t *R_chg, const uint8_t *act_idx, int n_act,
        const uint8_t *c_idx, int changed, uint32_t *rad, uint32_t *hit_idx, uint8_t *hit_dst,
        Py_ssize_t Q
    ) {
        return hapla_scan_chg_tri_nat(
            X, d_vec, head, next_u, R, R_chg, act_idx, n_act, c_idx, changed, rad,
            hit_idx, hit_dst, Q
        );
    }
    #endif
    #endif

    static inline int hapla_precedes_c(const uint64_t *a, const uint64_t *b, Py_ssize_t Q) {
        for (Py_ssize_t q = Q - 1; q >= 0; q--) {
            if (a[q] != b[q]) return a[q] < b[q];
        }
        return 0;
    }

    static Py_ssize_t hapla_furthest(
        const uint64_t *__restrict X,
        const uint32_t *__restrict w,
        const uint32_t *__restrict d,
        Py_ssize_t U,
        Py_ssize_t Q,
        uint32_t limit
    ) {
        Py_ssize_t best = -1, i = 0;
        uint32_t best_d = limit, best_w = 0;
    #if HAPLA_NEON
        for (; i + 4 <= U; i += 4) {
            uint32x4_t d4 = vld1q_u32(d + i);
            if (vmaxvq_u32(d4) >= best_d) {
                for (int t = 0; t < 4; t++) {
                    Py_ssize_t idx = i + t;
                    uint32_t di = d[idx];
                    if (di < best_d) continue;
                    if (di > best_d || best < 0) {
                        best = idx; best_d = di; best_w = w[idx];
                    } else {
                        uint32_t wi = w[idx];
                        if (wi > best_w || (wi == best_w && (
                            Q == 1
                            ? (X[idx] < X[best])
                            : hapla_precedes_c(X + idx * Q, X + best * Q, Q)
                        ))) {
                            best = idx; best_w = wi;
                        }
                    }
                }
            }
        }
    #endif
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

    static uint32_t hapla_max_u32(const uint32_t *__restrict d, Py_ssize_t U) {
        uint32_t mx = 0;
        Py_ssize_t i = 0;
    #if HAPLA_NEON
        if (U >= 4) {
            uint32x4_t vm = vdupq_n_u32(0);
            for (; i + 4 <= U; i += 4) {
                vm = vmaxq_u32(vm, vld1q_u32(d + i));
            }
            mx = vmaxvq_u32(vm);
        }
    #endif
        for (; i < U; i++) {
            if (d[i] > mx) mx = d[i];
        }
        return mx;
    }

    static inline int hapla_pack_word_complete(
        const uint8_t *__restrict G,
        Py_ssize_t H,
        Py_ssize_t j_beg,
        Py_ssize_t bits,
        Py_ssize_t h0,
        Py_ssize_t T,
        uint64_t *__restrict out
    ) {
        uint8_t bad = 0;
        memset(out, 0, (size_t)T * sizeof(uint64_t));
        Py_ssize_t j = 0;
        #if HAPLA_NEON
        uint8x16_t vbad = vdupq_n_u8(0);
        const uint8x16_t vfe = vdupq_n_u8(0xFEu);
        #elif HAPLA_SSE2
        __m128i vbad = _mm_setzero_si128();
        const __m128i vfe = _mm_set1_epi8((char)0xFEu);
        const __m128i v01 = _mm_set1_epi8(1);
        #endif
        for (; j + 8 <= bits; j += 8) {
            const uint8_t *__restrict r0 = G + (j_beg + j + 0) * H + h0;
            const uint8_t *__restrict r1 = G + (j_beg + j + 1) * H + h0;
            const uint8_t *__restrict r2 = G + (j_beg + j + 2) * H + h0;
            const uint8_t *__restrict r3 = G + (j_beg + j + 3) * H + h0;
            const uint8_t *__restrict r4 = G + (j_beg + j + 4) * H + h0;
            const uint8_t *__restrict r5 = G + (j_beg + j + 5) * H + h0;
            const uint8_t *__restrict r6 = G + (j_beg + j + 6) * H + h0;
            const uint8_t *__restrict r7 = G + (j_beg + j + 7) * H + h0;
            Py_ssize_t t = 0;
            #if HAPLA_NEON
            for (; t + 16 <= T; t += 16) {
                uint8x16_t a0 = vld1q_u8(r0 + t), a1 = vld1q_u8(r1 + t);
                uint8x16_t a2 = vld1q_u8(r2 + t), a3 = vld1q_u8(r3 + t);
                uint8x16_t a4 = vld1q_u8(r4 + t), a5 = vld1q_u8(r5 + t);
                uint8x16_t a6 = vld1q_u8(r6 + t), a7 = vld1q_u8(r7 + t);
                uint8x16_t any = vorrq_u8(
                    vorrq_u8(vorrq_u8(a0, a1), vorrq_u8(a2, a3)),
                    vorrq_u8(vorrq_u8(a4, a5), vorrq_u8(a6, a7))
                );
                vbad = vorrq_u8(vbad, vandq_u8(any, vfe));
                uint8x16_t p01 = vsliq_n_u8(a0, a1, 1);
                uint8x16_t p23 = vsliq_n_u8(a2, a3, 1);
                uint8x16_t p45 = vsliq_n_u8(a4, a5, 1);
                uint8x16_t p67 = vsliq_n_u8(a6, a7, 1);
                uint8x16_t vp = vsliq_n_u8(vsliq_n_u8(p01, p23, 2), vsliq_n_u8(p45, p67, 2), 4);
                uint8_t tmp[16];
                vst1q_u8(tmp, vp);
                for (int u = 0; u < 16; u++) {
                    out[t + u] |= (uint64_t)tmp[u] << j;
                }
            }
            #elif HAPLA_SSE2
            for (; t + 16 <= T; t += 16) {
                __m128i a0 = _mm_loadu_si128((const __m128i *)(r0 + t));
                __m128i a1 = _mm_loadu_si128((const __m128i *)(r1 + t));
                __m128i a2 = _mm_loadu_si128((const __m128i *)(r2 + t));
                __m128i a3 = _mm_loadu_si128((const __m128i *)(r3 + t));
                __m128i a4 = _mm_loadu_si128((const __m128i *)(r4 + t));
                __m128i a5 = _mm_loadu_si128((const __m128i *)(r5 + t));
                __m128i a6 = _mm_loadu_si128((const __m128i *)(r6 + t));
                __m128i a7 = _mm_loadu_si128((const __m128i *)(r7 + t));
                __m128i any = _mm_or_si128(
                    _mm_or_si128(_mm_or_si128(a0, a1), _mm_or_si128(a2, a3)),
                    _mm_or_si128(_mm_or_si128(a4, a5), _mm_or_si128(a6, a7))
                );
                vbad = _mm_or_si128(vbad, _mm_and_si128(any, vfe));
                a0 = _mm_and_si128(a0, v01); a1 = _mm_and_si128(a1, v01);
                a2 = _mm_and_si128(a2, v01); a3 = _mm_and_si128(a3, v01);
                a4 = _mm_and_si128(a4, v01); a5 = _mm_and_si128(a5, v01);
                a6 = _mm_and_si128(a6, v01); a7 = _mm_and_si128(a7, v01);
                __m128i p01 = _mm_or_si128(a0, _mm_add_epi8(a1, a1));
                __m128i p23 = _mm_or_si128(a2, _mm_add_epi8(a3, a3));
                __m128i p45 = _mm_or_si128(a4, _mm_add_epi8(a5, a5));
                __m128i p67 = _mm_or_si128(a6, _mm_add_epi8(a7, a7));
                __m128i p03 = _mm_or_si128(p01, _mm_slli_epi16(p23, 2));
                __m128i p47 = _mm_or_si128(p45, _mm_slli_epi16(p67, 2));
                __m128i vp = _mm_or_si128(p03, _mm_slli_epi16(p47, 4));
                uint8_t tmp[16];
                _mm_storeu_si128((__m128i *)tmp, vp);
                for (int u = 0; u < 16; u++) {
                    out[t + u] |= (uint64_t)tmp[u] << j;
                }
            }
            #endif
            for (; t < T; t++) {
                uint8_t b0 = r0[t], b1 = r1[t], b2 = r2[t], b3 = r3[t];
                uint8_t b4 = r4[t], b5 = r5[t], b6 = r6[t], b7 = r7[t];
                bad |= (uint8_t)((b0 | b1 | b2 | b3 | b4 | b5 | b6 | b7) & 0xFEu);
                uint64_t byte_val = (uint64_t)(
                    (b0 & 1u) | ((b1 & 1u) << 1) | ((b2 & 1u) << 2) | ((b3 & 1u) << 3) |
                    ((b4 & 1u) << 4) | ((b5 & 1u) << 5) | ((b6 & 1u) << 6) | ((b7 & 1u) << 7)
                );
                out[t] |= byte_val << j;
            }
        }
        for (; j < bits; j++) {
            const uint8_t *__restrict rj = G + (j_beg + j) * H + h0;
            for (Py_ssize_t t = 0; t < T; t++) {
                uint8_t v = rj[t];
                bad |= (uint8_t)(v & 0xFEu);
                out[t] |= (uint64_t)(v & 1u) << j;
            }
        }
        #if HAPLA_NEON
        if (vmaxvq_u8(vbad) != 0) bad = 1;
        #elif HAPLA_SSE2
        if (_mm_movemask_epi8(_mm_cmpeq_epi8(vbad, _mm_setzero_si128())) != 0xFFFF) bad = 1;
        #endif
        return bad != 0;
    }

    static inline int hapla_pack_word_missing(
        const uint8_t *__restrict G,
        Py_ssize_t H,
        Py_ssize_t j_beg,
        Py_ssize_t bits,
        Py_ssize_t h0,
        Py_ssize_t T,
        uint64_t *__restrict out,
        uint64_t *__restrict mask_out,
        uint8_t *__restrict miss_flag
    ) {
        int bad = 0;
        memset(out, 0, (size_t)T * sizeof(uint64_t));
        if (mask_out != NULL) {
            memset(mask_out, 0, (size_t)T * sizeof(uint64_t));
        }
        Py_ssize_t j = 0;
        for (; j + 8 <= bits; j += 8) {
            const uint8_t *__restrict r0 = G + (j_beg + j + 0) * H + h0;
            const uint8_t *__restrict r1 = G + (j_beg + j + 1) * H + h0;
            const uint8_t *__restrict r2 = G + (j_beg + j + 2) * H + h0;
            const uint8_t *__restrict r3 = G + (j_beg + j + 3) * H + h0;
            const uint8_t *__restrict r4 = G + (j_beg + j + 4) * H + h0;
            const uint8_t *__restrict r5 = G + (j_beg + j + 5) * H + h0;
            const uint8_t *__restrict r6 = G + (j_beg + j + 6) * H + h0;
            const uint8_t *__restrict r7 = G + (j_beg + j + 7) * H + h0;
            uint8_t hi_any = 0;
            for (Py_ssize_t t = 0; t < T; t++) {
                uint8_t b0 = r0[t], b1 = r1[t], b2 = r2[t], b3 = r3[t];
                uint8_t b4 = r4[t], b5 = r5[t], b6 = r6[t], b7 = r7[t];
                hi_any |= (uint8_t)((b0 | b1 | b2 | b3 | b4 | b5 | b6 | b7) & 0xFEu);
                uint64_t byte_val = (uint64_t)(
                    (b0 & 1u) | ((b1 & 1u) << 1) | ((b2 & 1u) << 2) | ((b3 & 1u) << 3) |
                    ((b4 & 1u) << 4) | ((b5 & 1u) << 5) | ((b6 & 1u) << 6) | ((b7 & 1u) << 7)
                );
                out[t] |= byte_val << j;
            }
            if (hi_any) {
                uint64_t clear_mask = ~(0xFFULL << j);
                for (Py_ssize_t t = 0; t < T; t++) {
                    uint8_t b0 = r0[t], b1 = r1[t], b2 = r2[t], b3 = r3[t];
                    uint8_t b4 = r4[t], b5 = r5[t], b6 = r6[t], b7 = r7[t];
                    if ((b0 | b1 | b2 | b3 | b4 | b5 | b6 | b7) & 0xFEu) {
                        uint8_t vals[8] = {b0, b1, b2, b3, b4, b5, b6, b7};
                        uint64_t xw = 0, mw = 0;
                        for (int u = 0; u < 8; u++) {
                            if (vals[u] <= 1u) {
                                xw |= (uint64_t)vals[u] << u;
                            } else if (vals[u] == 255u) {
                                mw |= 1ULL << u;
                                if (miss_flag != NULL) miss_flag[t] = 1;
                            } else {
                                bad = 1;
                            }
                        }
                        out[t] = (out[t] & clear_mask) | (xw << j);
                        if (mask_out != NULL) mask_out[t] |= mw << j;
                    }
                }
            }
        }
        for (; j < bits; j++) {
            const uint8_t *__restrict rj = G + (j_beg + j) * H + h0;
            uint8_t hi_any = 0;
            for (Py_ssize_t t = 0; t < T; t++) {
                uint8_t v = rj[t];
                hi_any |= (uint8_t)(v & 0xFEu);
                out[t] |= (uint64_t)(v & 1u) << j;
            }
            if (hi_any) {
                uint64_t clear_bit = ~(1ULL << j);
                for (Py_ssize_t t = 0; t < T; t++) {
                    uint8_t v = rj[t];
                    if (v & 0xFEu) {
                        out[t] &= clear_bit;
                        if (v == 255u) {
                            if (mask_out != NULL) mask_out[t] |= 1ULL << j;
                            if (miss_flag != NULL) miss_flag[t] = 1;
                        } else {
                            bad = 1;
                        }
                    }
                }
            }
        }
        return bad;
    }

    static inline void hapla_lik_accum(
        double *__restrict acc,
        const uint8_t *__restrict r_row,
        Py_ssize_t K,
        double o_j,
        double z_j
    ) {
        for (Py_ssize_t a = 0; a < K; a++) {
            acc[a] += r_row[a] ? o_j : z_j;
        }
    }

    static inline int hapla_pack_medians(
        const uint8_t *__restrict medians,
        Py_ssize_t K,
        Py_ssize_t B,
        Py_ssize_t Q,
        uint64_t *__restrict R
    ) {
        if (K <= 0) return 0;
        uint8_t bad = 0;
        memset(R, 0, (size_t)K * (size_t)Q * sizeof(uint64_t));
        for (Py_ssize_t k = 0; k < K; k++) {
            const uint8_t *__restrict row = medians + k * B;
            uint64_t *__restrict dst = R + k * Q;
            for (Py_ssize_t q = 0; q < Q; q++) {
                Py_ssize_t j_beg = q << 6;
                Py_ssize_t bits = B - j_beg;
                if (bits > 64) bits = 64;
                uint64_t word = 0;
                Py_ssize_t j = 0;
                for (; j + 8 <= bits; j += 8) {
                    const uint8_t *p = row + j_beg + j;
                    uint8_t b0 = p[0], b1 = p[1], b2 = p[2], b3 = p[3];
                    uint8_t b4 = p[4], b5 = p[5], b6 = p[6], b7 = p[7];
                    bad |= (uint8_t)((b0 | b1 | b2 | b3 | b4 | b5 | b6 | b7) & 0xFEu);
                    uint64_t bv = (uint64_t)(
                        (b0 & 1u) | ((b1 & 1u) << 1) | ((b2 & 1u) << 2) | ((b3 & 1u) << 3) |
                        ((b4 & 1u) << 4) | ((b5 & 1u) << 5) | ((b6 & 1u) << 6) | ((b7 & 1u) << 7)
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

    static Py_ssize_t hapla_predict_direct_b16(
        const uint64_t *__restrict X,
        const uint8_t *__restrict miss,
        const uint64_t *__restrict R,
        const uint8_t *__restrict act_idx,
        int K,
        Py_ssize_t H,
        uint32_t B,
        uint16_t *__restrict dir_gen,
        uint8_t *__restrict dir_val,
        uint16_t cur_gen,
        uint8_t *__restrict labels
    ) {
        uint32_t best_d;
        Py_ssize_t n_miss = 0;
        for (int k = 0; k < K; k++) {
            uint64_t rk = R[k];
            dir_gen[rk] = cur_gen;
            dir_val[rk] = (uint8_t)k;
        }
        if (miss == NULL) {
            for (Py_ssize_t h = 0; h < H; h++) {
                uint64_t key = X[h];
                if (dir_gen[key] != cur_gen) {
                    dir_val[key] = hapla_best_q1(key, R, act_idx, K, B, &best_d);
                    dir_gen[key] = cur_gen;
                }
                labels[h] = dir_val[key];
            }
        } else {
            for (Py_ssize_t h = 0; h < H; h++) {
                if (miss[h]) {
                    labels[h] = 255;
                    n_miss++;
                    continue;
                }
                uint64_t key = X[h];
                if (dir_gen[key] != cur_gen) {
                    dir_val[key] = hapla_best_q1(key, R, act_idx, K, B, &best_d);
                    dir_gen[key] = cur_gen;
                }
                labels[h] = dir_val[key];
            }
        }
        return n_miss;
    }

    static Py_ssize_t hapla_predict_hashed_q1(
        const uint64_t *__restrict X,
        const uint8_t *__restrict miss,
        const uint64_t *__restrict R,
        const uint8_t *__restrict act_idx,
        int K,
        Py_ssize_t H,
        uint32_t B,
        uint32_t *__restrict ht_gv,
        uint64_t *__restrict ht_key,
        uint32_t cur_gen,
        uint8_t *__restrict labels
    ) {
        Py_ssize_t used = 0, n_miss = 0;
        uint32_t best_d, gen_hi = cur_gen << 8;
        for (int k = 0; k < K; k++) {
            uint64_t word = R[k];
            Py_ssize_t key = (Py_ssize_t)(((word ^ (word >> 32)) * 11400714819323198485ULL) >> 50);
            int probe = 0;
            while (probe < 32) {
                uint32_t gv = ht_gv[key];
                if ((gv >> 8) != cur_gen) {
                    ht_gv[key] = gen_hi | (uint32_t)k;
                    ht_key[key] = word;
                    used++;
                    break;
                }
                if (ht_key[key] == word) {
                    ht_gv[key] = gen_hi | (uint32_t)k;
                    break;
                }
                key = (key + 1) & 16383;
                probe++;
            }
        }
        if (miss == NULL) {
            for (Py_ssize_t h = 0; h < H; h++) {
                uint64_t word = X[h];
                Py_ssize_t key = (Py_ssize_t)(
                    ((word ^ (word >> 32)) * 11400714819323198485ULL) >> 50
                );
                int probe = 0;
                int found = 0;
                uint8_t dst = 0;
                while (probe < 32) {
                    uint32_t gv = ht_gv[key];
                    if ((gv >> 8) != cur_gen) break;
                    if (ht_key[key] == word) {
                        dst = (uint8_t)(gv & 0xFFu);
                        found = 1;
                        break;
                    }
                    key = (key + 1) & 16383;
                    probe++;
                }
                if (!found) {
                    dst = hapla_best_q1(word, R, act_idx, K, B, &best_d);
                    if (probe < 32 && (ht_gv[key] >> 8) != cur_gen && used < 8192) {
                        ht_gv[key] = gen_hi | (uint32_t)dst;
                        ht_key[key] = word;
                        used++;
                    }
                }
                labels[h] = dst;
            }
        } else {
            for (Py_ssize_t h = 0; h < H; h++) {
                if (miss[h]) {
                    labels[h] = 255;
                    n_miss++;
                    continue;
                }
                uint64_t word = X[h];
                Py_ssize_t key = (Py_ssize_t)(
                    ((word ^ (word >> 32)) * 11400714819323198485ULL) >> 50
                );
                int probe = 0;
                int found = 0;
                uint8_t dst = 0;
                while (probe < 32) {
                    uint32_t gv = ht_gv[key];
                    if ((gv >> 8) != cur_gen) break;
                    if (ht_key[key] == word) {
                        dst = (uint8_t)(gv & 0xFFu);
                        found = 1;
                        break;
                    }
                    key = (key + 1) & 16383;
                    probe++;
                }
                if (!found) {
                    dst = hapla_best_q1(word, R, act_idx, K, B, &best_d);
                    if (probe < 32 && (ht_gv[key] >> 8) != cur_gen && used < 8192) {
                        ht_gv[key] = gen_hi | (uint32_t)dst;
                        ht_key[key] = word;
                        used++;
                    }
                }
                labels[h] = dst;
            }
        }
        return n_miss;
    }

    static Py_ssize_t hapla_predict_hashed_q2(
        const uint64_t *__restrict X,
        const uint8_t *__restrict miss,
        const uint64_t *__restrict R,
        const uint8_t *__restrict act_idx,
        int K,
        Py_ssize_t H,
        uint32_t B,
        uint32_t *__restrict ht_gv,
        uint32_t *__restrict ht_idx,
        uint32_t cur_gen,
        uint8_t *__restrict labels
    ) {
        Py_ssize_t used = 0, n_miss = 0;
        uint32_t best_d, gen_hi = cur_gen << 8;
        for (int k = 0; k < K; k++) {
            uint64_t w0 = R[(Py_ssize_t)k * 2], w1 = R[(Py_ssize_t)k * 2 + 1];
            uint64_t mix = (w0 ^ (w0 >> 32)) ^ (w1 * 0x9E3779B97F4A7C15ULL);
            Py_ssize_t key = (Py_ssize_t)(((mix ^ (mix >> 32)) * 11400714819323198485ULL) >> 50);
            int probe = 0;
            while (probe < 32) {
                uint32_t gv = ht_gv[key];
                if ((gv >> 8) != cur_gen) {
                    ht_gv[key] = gen_hi | (uint32_t)k;
                    ht_idx[key] = 0x80000000u | (uint32_t)k;
                    used++;
                    break;
                }
                const uint64_t *rp = R + (Py_ssize_t)(ht_idx[key] & 0xFFu) * 2;
                if (rp[0] == w0 && rp[1] == w1) {
                    ht_gv[key] = gen_hi | (uint32_t)k;
                    ht_idx[key] = 0x80000000u | (uint32_t)k;
                    break;
                }
                key = (key + 1) & 16383;
                probe++;
            }
        }
        if (miss == NULL) {
            for (Py_ssize_t h = 0; h < H; h++) {
                const uint64_t *xh = X + h * 2;
                uint64_t w0 = xh[0], w1 = xh[1];
                uint64_t mix = (w0 ^ (w0 >> 32)) ^ (w1 * 0x9E3779B97F4A7C15ULL);
                Py_ssize_t key = (Py_ssize_t)(
                    ((mix ^ (mix >> 32)) * 11400714819323198485ULL) >> 50
                );
                int probe = 0;
                int found = 0;
                uint8_t dst = 0;
                while (probe < 32) {
                    uint32_t gv = ht_gv[key];
                    if ((gv >> 8) != cur_gen) break;
                    uint32_t idx = ht_idx[key];
                    const uint64_t *xp = (idx & 0x80000000u)
                        ? (R + (Py_ssize_t)(idx & 0xFFu) * 2)
                        : (X + (Py_ssize_t)idx * 2);
                    if (xp[0] == w0 && xp[1] == w1) {
                        dst = (uint8_t)(gv & 0xFFu);
                        found = 1;
                        break;
                    }
                    key = (key + 1) & 16383;
                    probe++;
                }
                if (!found) {
                    dst = hapla_best_q2(xh, R, act_idx, K, B, &best_d);
                    if (probe < 32 && (ht_gv[key] >> 8) != cur_gen && used < 8192) {
                        ht_gv[key] = gen_hi | (uint32_t)dst;
                        ht_idx[key] = (uint32_t)h;
                        used++;
                    }
                }
                labels[h] = dst;
            }
        } else {
            for (Py_ssize_t h = 0; h < H; h++) {
                if (miss[h]) {
                    labels[h] = 255;
                    n_miss++;
                    continue;
                }
                const uint64_t *xh = X + h * 2;
                uint64_t w0 = xh[0], w1 = xh[1];
                uint64_t mix = (w0 ^ (w0 >> 32)) ^ (w1 * 0x9E3779B97F4A7C15ULL);
                Py_ssize_t key = (Py_ssize_t)(
                    ((mix ^ (mix >> 32)) * 11400714819323198485ULL) >> 50
                );
                int probe = 0;
                int found = 0;
                uint8_t dst = 0;
                while (probe < 32) {
                    uint32_t gv = ht_gv[key];
                    if ((gv >> 8) != cur_gen) break;
                    uint32_t idx = ht_idx[key];
                    const uint64_t *xp = (idx & 0x80000000u)
                        ? (R + (Py_ssize_t)(idx & 0xFFu) * 2)
                        : (X + (Py_ssize_t)idx * 2);
                    if (xp[0] == w0 && xp[1] == w1) {
                        dst = (uint8_t)(gv & 0xFFu);
                        found = 1;
                        break;
                    }
                    key = (key + 1) & 16383;
                    probe++;
                }
                if (!found) {
                    dst = hapla_best_q2(xh, R, act_idx, K, B, &best_d);
                    if (probe < 32 && (ht_gv[key] >> 8) != cur_gen && used < 8192) {
                        ht_gv[key] = gen_hi | (uint32_t)dst;
                        ht_idx[key] = (uint32_t)h;
                        used++;
                    }
                }
                labels[h] = dst;
            }
        }
        return n_miss;
    }

    static Py_ssize_t hapla_predict_hashed_multi(
        const uint64_t *__restrict X,
        const uint8_t *__restrict miss,
        const uint64_t *__restrict R,
        const uint32_t *__restrict pop_R,
        const uint8_t *__restrict act_idx,
        int K,
        Py_ssize_t H,
        Py_ssize_t Q,
        uint32_t B,
        uint32_t *__restrict ht_gv,
        uint32_t *__restrict ht_idx,
        uint32_t cur_gen,
        uint8_t *__restrict labels
    ) {
        Py_ssize_t used = 0, n_miss = 0;
        uint32_t best_d, gen_hi = cur_gen << 8;
        size_t row_bytes = (size_t)Q * sizeof(uint64_t);
        for (int k = 0; k < K; k++) {
            const uint64_t *rk = R + (Py_ssize_t)k * Q;
            uint64_t hv = 1469598103934665603ULL;
            for (Py_ssize_t q = 0; q < Q; q++) {
                hv = (hv ^ rk[q]) * 1099511628211ULL;
            }
            Py_ssize_t key = (Py_ssize_t)(((hv ^ (hv >> 32)) * 11400714819323198485ULL) >> 50);
            int probe = 0;
            while (probe < 32) {
                uint32_t gv = ht_gv[key];
                if ((gv >> 8) != cur_gen) {
                    ht_gv[key] = gen_hi | (uint32_t)k;
                    ht_idx[key] = 0x80000000u | (uint32_t)k;
                    used++;
                    break;
                }
                const uint64_t *rp = R + (Py_ssize_t)(ht_idx[key] & 0xFFu) * Q;
                if (memcmp(rp, rk, row_bytes) == 0) {
                    ht_gv[key] = gen_hi | (uint32_t)k;
                    ht_idx[key] = 0x80000000u | (uint32_t)k;
                    break;
                }
                key = (key + 1) & 16383;
                probe++;
            }
        }
        for (Py_ssize_t h = 0; h < H; h++) {
            if (miss != NULL && miss[h]) {
                labels[h] = 255;
                n_miss++;
                continue;
            }
            const uint64_t *xh = X + h * Q;
            uint64_t hv = 1469598103934665603ULL;
            for (Py_ssize_t q = 0; q < Q; q++) {
                hv = (hv ^ xh[q]) * 1099511628211ULL;
            }
            Py_ssize_t key = (Py_ssize_t)(((hv ^ (hv >> 32)) * 11400714819323198485ULL) >> 50);
            int probe = 0;
            int found = 0;
            uint8_t dst = 0;
            while (probe < 32) {
                uint32_t gv = ht_gv[key];
                if ((gv >> 8) != cur_gen) break;
                uint32_t idx = ht_idx[key];
                const uint64_t *xp = (idx & 0x80000000u)
                    ? (R + (Py_ssize_t)(idx & 0xFFu) * Q)
                    : (X + (Py_ssize_t)idx * Q);
                if (memcmp(xp, xh, row_bytes) == 0) {
                    dst = (uint8_t)(gv & 0xFFu);
                    found = 1;
                    break;
                }
                key = (key + 1) & 16383;
                probe++;
            }
            if (!found) {
                uint32_t px = 0;
                if (Q > 16) {
                    hapla_pop_rows(xh, &px, 1, Q);
                }
                dst = hapla_best_multi(xh, px, R, pop_R, act_idx, K, Q, B, &best_d);
                if (probe < 32 && (ht_gv[key] >> 8) != cur_gen && used < 8192) {
                    ht_gv[key] = gen_hi | (uint32_t)dst;
                    ht_idx[key] = (uint32_t)h;
                    used++;
                }
            }
            labels[h] = dst;
        }
        return n_miss;
    }

    static Py_ssize_t hapla_predict_scan(
        const uint64_t *__restrict X,
        const uint8_t *__restrict miss,
        const uint64_t *__restrict R,
        const uint32_t *__restrict pop_R,
        const uint8_t *__restrict act_idx,
        int K,
        Py_ssize_t H,
        Py_ssize_t Q,
        uint32_t B,
        uint8_t *__restrict labels
    ) {
        uint32_t best_d;
        Py_ssize_t n_miss = 0;
        if (Q == 1) {
            for (Py_ssize_t h = 0; h < H; h++) {
                if (miss != NULL && miss[h]) { labels[h] = 255; n_miss++; continue; }
                labels[h] = hapla_best_q1(X[h], R, act_idx, K, B, &best_d);
            }
        } else if (Q == 2) {
            for (Py_ssize_t h = 0; h < H; h++) {
                if (miss != NULL && miss[h]) { labels[h] = 255; n_miss++; continue; }
                labels[h] = hapla_best_q2(X + h * 2, R, act_idx, K, B, &best_d);
            }
        } else {
            for (Py_ssize_t h = 0; h < H; h++) {
                if (miss != NULL && miss[h]) { labels[h] = 255; n_miss++; continue; }
                const uint64_t *xh = X + h * Q;
                uint32_t px = 0;
                if (Q > 16) hapla_pop_rows(xh, &px, 1, Q);
                labels[h] = hapla_best_multi(xh, px, R, pop_R, act_idx, K, Q, B, &best_d);
            }
        }
        return n_miss;
    }
    """
    void hapla_init_cpu() noexcept nogil
    unsigned hapla_popcount(unsigned long long) noexcept nogil
    unsigned hapla_ctz(unsigned long long) noexcept nogil
    u8 hapla_best_q1(u64, const u64*, const u8*, int, u32, u32*) noexcept nogil
    u8 hapla_best_q2(const u64*, const u64*, const u8*, int, u32, u32*) noexcept nogil
    u8 hapla_best_multi(
        const u64*, u32, const u64*, const u32*, const u8*, int, Py_ssize_t, u32, u32*
    ) noexcept nogil
    void hapla_best_tri(
        const u64*, const u32*, const u32*, Py_ssize_t, const u64*, const u64*,
        const u8*, int, int, Py_ssize_t, u32, u32*, u8*
    ) noexcept nogil
    Py_ssize_t hapla_scan_chg1_q1(
        const u64*, u32*, const u8*, u32*, Py_ssize_t, u64, u8, int
    ) noexcept nogil
    Py_ssize_t hapla_scan_chg_q1(
        const u64*, u32*, const u8*, const u64*, const u8*, int, u32*, u8*, Py_ssize_t
    ) noexcept nogil
    Py_ssize_t hapla_scan_chg1_q2(
        const u64*, u32*, const u8*, const u64*, u8, int, u32*, Py_ssize_t
    ) noexcept nogil
    Py_ssize_t hapla_scan_chg_q2(
        const u64*, u32*, const u8*, const u64*, const u8*, int, u32*, u8*, Py_ssize_t
    ) noexcept nogil
    Py_ssize_t hapla_scan_chg1_multi(
        const u64*, const u32*, u32*, const u8*, const u64*, u32, u8, int, u32*,
        Py_ssize_t, Py_ssize_t
    ) noexcept nogil
    Py_ssize_t hapla_scan_chg_multi(
        const u64*, const u32*, u32*, const u8*, const u64*, const u32*, const u8*,
        int, u32*, u8*, Py_ssize_t, Py_ssize_t
    ) noexcept nogil
    Py_ssize_t hapla_scan_chg_tri(
        const u64*, u32*, const u32*, const u32*, const u64*, const u64*, const u8*,
        int, const u8*, int, u32*, u32*, u8*, Py_ssize_t
    ) noexcept nogil
    u32 hapla_dist_words(const u64*, const u64*, Py_ssize_t) noexcept nogil
    void hapla_pop_rows(const u64*, u32*, Py_ssize_t, Py_ssize_t) noexcept nogil
    u64 hapla_median_word(const u32*, Py_ssize_t, u32) noexcept nogil
    Py_ssize_t hapla_furthest(
        const u64*, const u32*, const u32*, Py_ssize_t, Py_ssize_t, u32
    ) noexcept nogil
    u32 hapla_max_u32(const u32*, Py_ssize_t) noexcept nogil
    int hapla_pack_word_complete(
        const u8*, Py_ssize_t, Py_ssize_t, Py_ssize_t, Py_ssize_t, Py_ssize_t, u64*
    ) noexcept nogil
    int hapla_pack_word_missing(
        const u8*, Py_ssize_t, Py_ssize_t, Py_ssize_t, Py_ssize_t, Py_ssize_t,
        u64*, u64*, u8*
    ) noexcept nogil
    void hapla_lik_accum(double*, const u8*, Py_ssize_t, double, double) noexcept nogil
    int hapla_pack_medians(const u8*, Py_ssize_t, Py_ssize_t, Py_ssize_t, u64*) noexcept nogil
    Py_ssize_t hapla_predict_direct_b16(
        const u64*, const u8*, const u64*, const u8*, int, Py_ssize_t, u32,
        uint16_t*, u8*, uint16_t, u8*
    ) noexcept nogil
    Py_ssize_t hapla_predict_hashed_q1(
        const u64*, const u8*, const u64*, const u8*, int, Py_ssize_t, u32,
        u32*, u64*, u32, u8*
    ) noexcept nogil
    Py_ssize_t hapla_predict_hashed_q2(
        const u64*, const u8*, const u64*, const u8*, int, Py_ssize_t, u32,
        u32*, u32*, u32, u8*
    ) noexcept nogil
    Py_ssize_t hapla_predict_hashed_multi(
        const u64*, const u8*, const u64*, const u32*, const u8*, int, Py_ssize_t,
        Py_ssize_t, u32, u32*, u32*, u32, u8*
    ) noexcept nogil
    Py_ssize_t hapla_predict_scan(
        const u64*, const u8*, const u64*, const u32*, const u8*, int, Py_ssize_t,
        Py_ssize_t, u32, u8*
    ) noexcept nogil

hapla_init_cpu()


### Grow-only native workspace reused across windows on one worker thread
cdef class ClusterScratch:
    cdef:
        u32* inverse
        Py_ssize_t cap_H
        u64* X
        Py_ssize_t cap_X_words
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
        u64* tile_x
        Py_ssize_t cap_tile_words

        # Root-block cache for adaptive hierarchical deduplication
        u64* root_X
        Py_ssize_t cap_root_X
        u32* root_w
        Py_ssize_t cap_root_U
        u32* root_inv
        Py_ssize_t cap_root_H
        u32* miss_idx
        u64* miss_X
        u64* miss_M
        Py_ssize_t cap_miss
        Py_ssize_t cap_miss_words
        u32* root_to_child
        Py_ssize_t cap_r2c
        u32* miss_to_child
        Py_ssize_t cap_m2c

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
        self.tile_x = NULL
        self.root_X = NULL
        self.root_w = NULL
        self.root_inv = NULL
        self.miss_idx = NULL
        self.miss_X = NULL
        self.miss_M = NULL
        self.root_to_child = NULL
        self.miss_to_child = NULL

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
        free(self.tile_x)
        free(self.root_X)
        free(self.root_w)
        free(self.root_inv)
        free(self.miss_idx)
        free(self.miss_X)
        free(self.miss_M)
        free(self.root_to_child)
        free(self.miss_to_child)

    ### Ensure haplotype inverse-map buffer capacity
    cdef int ensureH(self, Py_ssize_t H) noexcept nogil:
        cdef void* p
        if H <= self.cap_H:
            return 0
        p = realloc(self.inverse, <size_t>H * sizeof(u32))
        if p == NULL:
            return -1
        self.inverse = <u32*>p
        self.cap_H = H
        return 0

    ### Ensure hash-table slot buffer capacity
    cdef int ensureHT(self, Py_ssize_t cap) noexcept nogil:
        cdef void* p
        if cap <= self.cap_ht:
            return 0
        p = realloc(self.ht_slots, <size_t>cap * sizeof(u32))
        if p == NULL:
            return -1
        self.ht_slots = <u32*>p
        self.cap_ht = cap
        return 0

    ### Ensure unique-pattern buffer capacity
    cdef int ensureUniqueCap(self, Py_ssize_t cap_u, Py_ssize_t Q) noexcept nogil:
        cdef void* p
        cdef Py_ssize_t need_words = cap_u * Q
        if cap_u > self.cap_U:
            p = realloc(self.w, <size_t>cap_u * sizeof(u32))
            if p == NULL:
                return -1
            self.w = <u32*>p
            p = realloc(self.z, <size_t>cap_u * sizeof(u8))
            if p == NULL:
                return -1
            self.z = <u8*>p
            p = realloc(self.d, <size_t>cap_u * sizeof(u32))
            if p == NULL:
                return -1
            self.d = <u32*>p
            p = realloc(self.pop_X, <size_t>cap_u * sizeof(u32))
            if p == NULL:
                return -1
            self.pop_X = <u32*>p
            p = realloc(self.prev_u, <size_t>cap_u * sizeof(u32))
            if p == NULL:
                return -1
            self.prev_u = <u32*>p
            p = realloc(self.next_u, <size_t>cap_u * sizeof(u32))
            if p == NULL:
                return -1
            self.next_u = <u32*>p
            p = realloc(self.hit_idx, <size_t>cap_u * sizeof(u32))
            if p == NULL:
                return -1
            self.hit_idx = <u32*>p
            p = realloc(self.tmp_d0, <size_t>cap_u * sizeof(u32))
            if p == NULL:
                return -1
            self.tmp_d0 = <u32*>p
            p = realloc(self.hit_dst, <size_t>cap_u * sizeof(u8))
            if p == NULL:
                return -1
            self.hit_dst = <u8*>p
            p = realloc(self.u_to_label, <size_t>cap_u * sizeof(u8))
            if p == NULL:
                return -1
            self.u_to_label = <u8*>p
            self.cap_U = cap_u
        if need_words > self.cap_X_words:
            p = realloc(self.X, <size_t>need_words * sizeof(u64))
            if p == NULL:
                return -1
            self.X = <u64*>p
            self.cap_X_words = need_words
        return 0

    ### Ensure variant and word-stride buffer capacity
    cdef int ensureBQ(self, Py_ssize_t B, Py_ssize_t Q, int K_max) noexcept nogil:
        cdef void* p
        cdef Py_ssize_t need_cb = <Py_ssize_t>K_max * B
        if need_cb > self.cap_CB:
            p = realloc(self.C, <size_t>need_cb * sizeof(u32))
            if p == NULL:
                return -1
            self.C = <u32*>p
            self.cap_CB = need_cb
        if B > self.cap_B:
            p = realloc(self.sums, <size_t>B * sizeof(u32))
            if p == NULL:
                return -1
            self.sums = <u32*>p
            self.cap_B = B
        if Q > self.cap_Q:
            p = realloc(self.flip, <size_t>Q * sizeof(u64))
            if p == NULL:
                return -1
            self.flip = <u64*>p
            p = realloc(self.R, <size_t>(256 * Q) * sizeof(u64))
            if p == NULL:
                return -1
            self.R = <u64*>p
            p = realloc(self.R_old, <size_t>(256 * Q) * sizeof(u64))
            if p == NULL:
                return -1
            self.R_old = <u64*>p
            p = realloc(self.R_act, <size_t>(256 * Q) * sizeof(u64))
            if p == NULL:
                return -1
            self.R_act = <u64*>p
            p = realloc(self.R_chg, <size_t>(256 * Q) * sizeof(u64))
            if p == NULL:
                return -1
            self.R_chg = <u64*>p
            self.cap_Q = Q
        return 0

    ### Ensure packing tile buffer capacity
    cdef int ensureTile(self, Py_ssize_t words_needed) noexcept nogil:
        cdef void* p
        if words_needed <= self.cap_tile_words:
            return 0
        p = realloc(self.tile_x, <size_t>words_needed * sizeof(u64))
        if p == NULL:
            return -1
        self.tile_x = <u64*>p
        self.cap_tile_words = words_needed
        return 0

    ### Ensure root-block cache buffer capacity
    cdef int ensureRoot(self, Py_ssize_t H, Py_ssize_t U_root, Py_ssize_t Q) noexcept nogil:
        cdef void* p
        cdef Py_ssize_t need_words = U_root * Q
        if H > self.cap_root_H:
            p = realloc(self.root_inv, <size_t>H * sizeof(u32))
            if p == NULL:
                return -1
            self.root_inv = <u32*>p
            self.cap_root_H = H
        if U_root > self.cap_root_U:
            p = realloc(self.root_w, <size_t>U_root * sizeof(u32))
            if p == NULL:
                return -1
            self.root_w = <u32*>p
            self.cap_root_U = U_root
        if need_words > self.cap_root_X:
            p = realloc(self.root_X, <size_t>need_words * sizeof(u64))
            if p == NULL:
                return -1
            self.root_X = <u64*>p
            self.cap_root_X = need_words
        if U_root > self.cap_r2c:
            p = realloc(self.root_to_child, <size_t>U_root * sizeof(u32))
            if p == NULL:
                return -1
            self.root_to_child = <u32*>p
            self.cap_r2c = U_root
        return 0

    ### Ensure missing-haplotype cache buffer capacity
    cdef int ensureMiss(self, Py_ssize_t cap_m, Py_ssize_t Q) noexcept nogil:
        cdef void* p
        cdef Py_ssize_t need_words = cap_m * Q
        if cap_m > self.cap_miss:
            p = realloc(self.miss_idx, <size_t>cap_m * sizeof(u32))
            if p == NULL:
                return -1
            self.miss_idx = <u32*>p
            self.cap_miss = cap_m
        if need_words > self.cap_miss_words:
            p = realloc(self.miss_X, <size_t>need_words * sizeof(u64))
            if p == NULL:
                return -1
            self.miss_X = <u64*>p
            p = realloc(self.miss_M, <size_t>need_words * sizeof(u64))
            if p == NULL:
                return -1
            self.miss_M = <u64*>p
            self.cap_miss_words = need_words
        if cap_m > self.cap_m2c:
            p = realloc(self.miss_to_child, <size_t>cap_m * sizeof(u32))
            if p == NULL:
                return -1
            self.miss_to_child = <u32*>p
            self.cap_m2c = cap_m
        return 0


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


### Sort up to 255 exact patterns in canonical reversed-SNP order without radix buckets
cdef void sortSmallPatterns(const u64* X, u32* order, Py_ssize_t U, Py_ssize_t Q) noexcept nogil:
    cdef:
        Py_ssize_t i, j, gap
        u32 key
        u64 key_w
    for i in range(U):
        order[i] = <u32>i
    if U <= 1:
        return
    if Q == 1:
        gap = 1
        while gap < U // 3:
            gap = gap * 3 + 1
        while gap >= 1:
            for i in range(gap, U):
                key = order[i]
                key_w = X[key]
                j = i
                while j >= gap and X[order[j - gap]] > key_w:
                    order[j] = order[j - gap]
                    j -= gap
                order[j] = key
            gap //= 3
    else:
        gap = 1
        while gap < U // 3:
            gap = gap * 3 + 1
        while gap >= 1:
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


### Grow open-addressing hash table and rehash existing U patterns
cdef int growHashTable(
    ClusterScratch sc,
    Py_ssize_t U,
    Py_ssize_t Q,
    Py_ssize_t* ht_cap_p,
    int* ht_shift_p,
) noexcept nogil:
    cdef:
        Py_ssize_t new_cap = ht_cap_p[0] << 1
        Py_ssize_t mask = new_cap - 1, slot, u
        int new_shift = hashShift(new_cap)
        u32* slots
        u64* X
    if sc.ensureHT(new_cap) < 0:
        return -1
    if sc.ensureUniqueCap(new_cap >> 1, Q) < 0:
        return -1
    slots = sc.ht_slots
    X = sc.X
    memset(slots, 0xFF, <size_t>new_cap * sizeof(u32))
    if Q == 1:
        for u in range(U):
            slot = hashWord(X[u], new_shift)
            while slots[slot] != EMPTY:
                slot = (slot + 1) & mask
            slots[slot] = <u32>u
    else:
        for u in range(U):
            slot = hashWords(X + u * Q, Q, new_shift)
            while slots[slot] != EMPTY:
                slot = (slot + 1) & mask
            slots[slot] = <u32>u
    ht_cap_p[0] = new_cap
    ht_shift_p[0] = new_shift
    return 0


### Insert one single-word pattern into open-addressing hash table
cdef inline Py_ssize_t insertQ1(
    ClusterScratch sc,
    u64 word,
    u32 weight,
    Py_ssize_t* U_p,
    Py_ssize_t* ht_cap_p,
    int* ht_shift_p,
) noexcept nogil:
    cdef:
        Py_ssize_t mask = ht_cap_p[0] - 1
        Py_ssize_t slot = hashWord(word, ht_shift_p[0])
        u32* slots = sc.ht_slots
        u64* X = sc.X
        u32 u
        Py_ssize_t U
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
        Py_ssize_t mask = ht_cap_p[0] - 1
        Py_ssize_t slot = hashWords(words, Q, ht_shift_p[0]), q
        u32* slots = sc.ht_slots
        u64* X = sc.X
        u64* cand
        u32 u
        Py_ssize_t U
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


### Extract a bit interval [offset, offset + B) from a packed multiword row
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
    const u64* mask_row,
    Py_ssize_t src_Q,
    Py_ssize_t start,
    int shift,
    u64 tail,
    Py_ssize_t Q,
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
    const u64* mask_row,
    Py_ssize_t src_Q,
    Py_ssize_t start,
    int shift,
    u64 tail,
    Py_ssize_t Q,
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
        if Q == 1:
            for h0 in range(0, H, 1024):
                T = min(1024, H - h0)
                if missing:
                    if hapla_pack_word_missing(g_ptr, H, 0, B, h0, T, x_ptr + h0, m_ptr + h0, NULL):
                        bad = True
                else:
                    if hapla_pack_word_complete(g_ptr, H, 0, B, h0, T, x_ptr + h0):
                        bad = True
        else:
            for h0 in range(0, H, 1024):
                T = min(1024, H - h0)
                for q in range(Q):
                    j_beg = q << 6
                    bits = min(64, B - j_beg)
                    if missing:
                        if hapla_pack_word_missing(
                            g_ptr, H, j_beg, bits, h0, T, tmp_x, tmp_m, NULL
                        ):
                            bad = True
                        for t in range(T):
                            x_ptr[(h0 + t) * Q + q] = tmp_x[t]
                            m_ptr[(h0 + t) * Q + q] = tmp_m[t]
                    else:
                        if hapla_pack_word_complete(g_ptr, H, j_beg, bits, h0, T, tmp_x):
                            bad = True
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


### Move allele counts only at set bits of a canonical packed haplotype
cdef inline void moveCountsQ1(
    u64 value,
    u32* C,
    u32* n,
    int old,
    int dst,
    u32 weight,
    Py_ssize_t B,
) noexcept nogil:
    cdef:
        u32* c_old = C + <Py_ssize_t>old * B
        u32* c_dst = C + <Py_ssize_t>dst * B
        unsigned j
    n[old] -= weight
    n[dst] += weight
    while value:
        j = hapla_ctz(value)
        c_old[j] -= weight
        c_dst[j] += weight
        value &= value - 1


### Move allele counts only at set bits of a multiword packed haplotype
cdef inline void moveCountsMulti(
    const u64* x,
    u32* C,
    u32* n,
    int old,
    int dst,
    u32 weight,
    Py_ssize_t B,
    Py_ssize_t Q,
) noexcept nogil:
    cdef:
        u32* c_old = C + <Py_ssize_t>old * B
        u32* c_dst = C + <Py_ssize_t>dst * B
        Py_ssize_t q, base, j
        u64 value
    n[old] -= weight
    n[dst] += weight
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
    u32 i,
    u8 old,
    u8 dst,
    u32* head,
    u32* prev_u,
    u32* next_u,
) noexcept nogil:
    cdef:
        u32 p = prev_u[i]
        u32 nx = next_u[i]
        u32 dh
    if p != EMPTY:
        next_u[p] = nx
    else:
        head[old] = nx
    if nx != EMPTY:
        prev_u[nx] = p
    dh = head[dst]
    prev_u[i] = EMPTY
    next_u[i] = dh
    if dh != EMPTY:
        prev_u[dh] = i
    head[dst] = i


### Move one pattern between clusters, updating counts, radius, and intrusive list
cdef inline void _applyMove(
    const u64* X,
    u32* C,
    u32* n,
    const u32* w,
    u8* moved,
    u8* z,
    const u32* d_vec,
    u32* rad,
    u32* head,
    u32* prev_u,
    u32* next_u,
    Py_ssize_t i,
    int old,
    int dst,
    Py_ssize_t B,
    Py_ssize_t Q,
) noexcept nogil:
    if Q == 1:
        moveCountsQ1(X[i], C, n, old, dst, w[i], B)
    else:
        moveCountsMulti(X + i * Q, C, n, old, dst, w[i], B, Q)
    moved[old] = moved[dst] = 1
    z[i] = dst
    if d_vec[i] > rad[dst]:
        rad[dst] = d_vec[i]
    listMove(<u32>i, old, dst, head, prev_u, next_u)


### Split triangle-inequality Pass 1 & Pass 2 with compact active medians
cdef void assignSplit(
    ClusterScratch sc,
    Py_ssize_t U,
    Py_ssize_t B,
    Py_ssize_t Q,
    u32* n,
    u8* active,
    u8* a_old,
    u8* moved,
    u32* head,
    u32* pop_R,
    u32* rad,
    int slots,
) noexcept nogil:
    cdef:
        u8[256] act_idx
        u8[256] c_idx
        u32[256] pop_R_act
        u32[256] pop_R_chg
        u8[256] shifted_k
        u8[256] deact_k
        int k, n_act = 0, changed = 0, n_shifted = 0, n_deact = 0
        Py_ssize_t q, cnt, n_hit = 0, idx, i
        u32 cur, best = 0, d_new, rmax
        u8 dst, k0, ck, dk
        bint diff
        u64 rk0
        u64* R = sc.R
        u64* R_old = sc.R_old
        u64* R_act = sc.R_act
        u64* R_chg = sc.R_chg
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

    # Build compact active and dirty tables; retain R_old[dk] for deactivated clusters
    for k in range(slots):
        if active[k]:
            act_idx[n_act] = <u8>k
            if Q == 1:
                R_act[n_act] = R[k]
                diff = R[k] != R_old[k]
                R_old[k] = R[k]
            else:
                memcpy(
                    R_act + <Py_ssize_t>n_act * Q,
                    R + <Py_ssize_t>k * Q,
                    <size_t>Q * sizeof(u64),
                )
                if Q > 16:
                    pop_R_act[n_act] = pop_R[k]
                diff = False
                for q in range(Q):
                    if R[k * Q + q] != R_old[k * Q + q]:
                        diff = True
                        R_old[k * Q + q] = R[k * Q + q]
            n_act += 1
            if not a_old[k] or diff:
                c_idx[changed] = <u8>k
                if Q == 1:
                    R_chg[changed] = R[k]
                else:
                    memcpy(
                        R_chg + <Py_ssize_t>changed * Q,
                        R + <Py_ssize_t>k * Q,
                        <size_t>Q * sizeof(u64),
                    )
                    if Q > 16:
                        pop_R_chg[changed] = pop_R[k]
                changed += 1
                if a_old[k]:
                    shifted_k[n_shifted] = <u8>k
                    n_shifted += 1
        elif a_old[k]:
            deact_k[n_deact] = <u8>k
            n_deact += 1
        a_old[k] = active[k]

    # Reassign shifted clusters via monotone filter and triangle inequality
    for k in range(n_shifted):
        ck = shifted_k[k]
        cur = head[ck]
        cnt = 0
        rmax = 0
        if Q == 1:
            rk0 = R[ck]
            while cur != EMPTY:
                d_new = hapla_dist_words(&X[cur], &rk0, 1)
                if d_new <= d_vec[cur]:
                    d_vec[cur] = d_new
                    if d_new > rmax:
                        rmax = d_new
                else:
                    hit_idx[cnt] = cur
                    tmp_d0[cnt] = d_new
                    cnt += 1
                cur = next_u[cur]
        else:
            while cur != EMPTY:
                d_new = hapla_dist_words(X + <Py_ssize_t>cur * Q, R + <Py_ssize_t>ck * Q, Q)
                if d_new <= d_vec[cur]:
                    d_vec[cur] = d_new
                    if d_new > rmax:
                        rmax = d_new
                else:
                    hit_idx[cnt] = cur
                    tmp_d0[cnt] = d_new
                    cnt += 1
                cur = next_u[cur]
        rad[ck] = rmax
        if cnt:
            if n_act >= 24 and cnt >= 8:
                hapla_best_tri(
                    X, hit_idx, tmp_d0, cnt, R + <Py_ssize_t>ck * Q,
                    R_act, act_idx, n_act, ck, Q, <u32>B, d_vec, hit_dst,
                )
            elif Q == 1:
                for idx in range(cnt):
                    i = hit_idx[idx]
                    hit_dst[idx] = hapla_best_q1(X[i], R_act, act_idx, n_act, <u32>B, &best)
                    d_vec[i] = best
            elif Q == 2:
                for idx in range(cnt):
                    i = hit_idx[idx]
                    hit_dst[idx] = hapla_best_q2(X + i * 2, R_act, act_idx, n_act, <u32>B, &best)
                    d_vec[i] = best
            else:
                for idx in range(cnt):
                    i = hit_idx[idx]
                    hit_dst[idx] = hapla_best_multi(
                        X + i * Q, pop_X[i] if Q > 16 else 0, R_act, pop_R_act,
                        act_idx, n_act, Q, <u32>B, &best,
                    )
                    d_vec[i] = best
            for idx in range(cnt):
                i = hit_idx[idx]
                dst = hit_dst[idx]
                if d_vec[i] > rad[dst]:
                    rad[dst] = d_vec[i]
                if dst != ck:
                    _applyMove(
                        X, C, n, w, moved, z, d_vec, rad, head, prev_u, next_u, i, ck, dst, B, Q
                    )

    # Reassign deactivated clusters using their prior centers
    for k in range(n_deact):
        dk = deact_k[k]
        cur = head[dk]
        cnt = 0
        while cur != EMPTY:
            hit_idx[cnt] = cur
            tmp_d0[cnt] = d_vec[cur]
            cnt += 1
            cur = next_u[cur]
        rad[dk] = 0
        if cnt:
            if n_act >= 24 and cnt >= 8:
                hapla_best_tri(
                    X, hit_idx, tmp_d0, cnt, R_old + <Py_ssize_t>dk * Q,
                    R_act, act_idx, n_act, -1, Q, <u32>B, d_vec, hit_dst,
                )
            elif Q == 1:
                for idx in range(cnt):
                    i = hit_idx[idx]
                    hit_dst[idx] = hapla_best_q1(X[i], R_act, act_idx, n_act, <u32>B, &best)
                    d_vec[i] = best
            elif Q == 2:
                for idx in range(cnt):
                    i = hit_idx[idx]
                    hit_dst[idx] = hapla_best_q2(X + i * 2, R_act, act_idx, n_act, <u32>B, &best)
                    d_vec[i] = best
            else:
                for idx in range(cnt):
                    i = hit_idx[idx]
                    hit_dst[idx] = hapla_best_multi(
                        X + i * Q, pop_X[i] if Q > 16 else 0, R_act, pop_R_act,
                        act_idx, n_act, Q, <u32>B, &best,
                    )
                    d_vec[i] = best
            for idx in range(cnt):
                i = hit_idx[idx]
                _applyMove(
                    X, C, n, w, moved, z, d_vec, rad, head, prev_u, next_u, i, dk, hit_dst[idx],
                    B, Q,
                )

    # Scan unique patterns against changed centers
    if changed == 0:
        return
    if Q > 16 and n_act >= 16:
        n_hit = hapla_scan_chg_tri(
            X, d_vec, head, next_u, R, R_chg, act_idx, n_act, c_idx, changed, rad,
            hit_idx, hit_dst, Q,
        )
        for idx in range(n_hit):
            i = hit_idx[idx]
            _applyMove(
                X, C, n, w, moved, z, d_vec, rad, head, prev_u, next_u, i, z[i], hit_dst[idx], B, Q
            )
        return

    if changed == 1:
        k0 = c_idx[0]
        if Q == 1:
            n_hit = hapla_scan_chg1_q1(X, d_vec, z, hit_idx, U, R_chg[0], k0, k0 == slots - 1)
        elif Q == 2:
            n_hit = hapla_scan_chg1_q2(X, d_vec, z, R_chg, k0, k0 == slots - 1, hit_idx, U)
        else:
            n_hit = hapla_scan_chg1_multi(
                X, pop_X, d_vec, z, R_chg, pop_R_chg[0] if Q > 16 else 0,
                k0, k0 == slots - 1, hit_idx, U, Q,
            )
        for idx in range(n_hit):
            i = hit_idx[idx]
            _applyMove(X, C, n, w, moved, z, d_vec, rad, head, prev_u, next_u, i, z[i], k0, B, Q)
    else:
        if Q == 1:
            n_hit = hapla_scan_chg_q1(X, d_vec, z, R_chg, c_idx, changed, hit_idx, hit_dst, U)
        elif Q == 2:
            n_hit = hapla_scan_chg_q2(X, d_vec, z, R_chg, c_idx, changed, hit_idx, hit_dst, U)
        else:
            n_hit = hapla_scan_chg_multi(
                X, pop_X, d_vec, z, R_chg, pop_R_chg, c_idx, changed, hit_idx, hit_dst, U, Q
            )
        for idx in range(n_hit):
            i = hit_idx[idx]
            _applyMove(
                X, C, n, w, moved, z, d_vec, rad, head, prev_u, next_u, i, z[i], hit_dst[idx], B, Q
            )


### Update medians branchlessly only where counts moved, and retire empty clusters
cdef bint updateMedians(
    u64* R,
    const u32* C,
    const u32* n,
    u8* active,
    u8* moved,
    u32* pop_R,
    int slots,
    Py_ssize_t B,
    Py_ssize_t Q,
) noexcept nogil:
    cdef:
        int k
        Py_ssize_t q, stop, base
        u32 half, psum
        u64 word
        const u32* crow
        bint changed = False
    for k in range(slots):
        if not moved[k]:
            continue
        moved[k] = 0
        if active[k] and n[k] == 0:
            active[k] = 0
            changed = True
            continue
        if active[k]:
            half = n[k] >> 1
            crow = C + <Py_ssize_t>k * B
            if Q == 1:
                word = hapla_median_word(crow, B, half)
                if R[k] != word:
                    R[k] = word
                    changed = True
            else:
                psum = 0
                for q in range(Q):
                    base = q << 6
                    stop = min(B, base + 64)
                    word = hapla_median_word(crow + base, stop - base, half)
                    if R[k * Q + q] != word:
                        R[k * Q + q] = word
                        changed = True
                    if Q > 16 and word:
                        psum += hapla_popcount(word)
                if Q > 16:
                    pop_R[k] = psum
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
    u32* head,
    u32* pop_R,
    u32* rad,
    int slots,
    int limit,
    u32 minimum,
) noexcept nogil:
    cdef:
        int k, small
        u32 low
        bint changed
    small, low = -1, <u32>0xFFFFFFFF
    for k in range(slots):
        if active[k] and n[k] <= low:
            small, low = k, n[k]
    if low >= minimum:
        return True
    for _ in range(limit):
        if low < minimum:
            active[small] = 0
        assignSplit(sc, U, B, Q, n, active, a_old, moved, head, pop_R, rad, slots)
        changed = updateMedians(sc.R, sc.C, n, active, moved, pop_R, slots, B, Q)
        small, low = -1, <u32>0xFFFFFFFF
        for k in range(slots):
            if active[k] and n[k] <= low:
                small, low = k, n[k]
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
        int k, slot, it, K = 0
        u32 n_low = <u32>0xFFFFFFFF, wi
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
        u32[256] head
        u32[256] pop_R
        u32[256] rad
        u8[256] remap
        u32[256] order_small
        u8 old_c

    # Single-pattern window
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
    if Q == 1:
        for i in range(U):
            wi = w[i]
            if wi < n_low:
                n_low = wi
            word = X[i]
            while word:
                sums[hapla_ctz(word)] += wi
                word &= word - 1
    else:
        for i in range(U):
            wi = w[i]
            if wi < n_low:
                n_low = wi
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
    memset(head, 0xFF, <size_t>K_max * sizeof(u32))
    memset(pop_R, 0, <size_t>K_max * sizeof(u32))
    memset(rad, 0, <size_t>K_max * sizeof(u32))
    memset(R, 0, <size_t>Q * sizeof(u64))
    memset(R_old, 0, <size_t>Q * sizeof(u64))
    memcpy(C, sums, <size_t>B * sizeof(u32))

    slot = 1
    active[0] = 1
    a_old[0] = 1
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
            assignSplit(sc, U, B, Q, n, active, a_old, moved, head, pop_R, rad, slot)
        cand = -1
        if slot < K_max:
            cand = hapla_furthest(X, w, d_vec, U, Q, d_lim)
        elif not capped:
            if hapla_max_u32(d_vec, U) >= d_lim:
                capped = True
        born = cand >= 0
        if born:
            old_c = z[cand]
            memset(C + <Py_ssize_t>slot * B, 0, <size_t>B * sizeof(u32))
            if Q == 1:
                moveCountsQ1(X[cand], C, n, old_c, slot, w[cand], B)
                R[slot] = X[cand]
                R_old[slot] = 0
            else:
                moveCountsMulti(X + cand * Q, C, n, old_c, slot, w[cand], B, Q)
                memcpy(R + <Py_ssize_t>slot * Q, X + cand * Q, <size_t>Q * sizeof(u64))
                memset(R_old + <Py_ssize_t>slot * Q, 0, <size_t>Q * sizeof(u64))
                if Q > 16:
                    pop_R[slot] = pop_X[cand]
            moved[old_c] = 1
            moved[slot] = 0
            z[cand] = <u8>slot
            d_vec[cand] = 0
            rad[slot] = 0
            listMove(<u32>cand, old_c, <u8>slot, head, prev_u, next_u)
            active[slot] = 1
            a_old[slot] = 0
            slot += 1
        changed = updateMedians(R, C, n, active, moved, pop_R, slot, B, Q)
        if not born and not changed:
            done = True
            break
    if not done:
        return 1

    # Pruning loop
    if not pruneFast(sc, U, B, Q, n, active, a_old, moved, head, pop_R, rad, slot, n_iter, n_min):
        return 2

    # Export kept cluster indices, sizes, and unique-pattern label map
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


### Deduplicate G directly into sc using fused L1-tiled bit-packing and hashing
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
        Py_ssize_t ht_cap, tile_T
        int ht_shift
        bint direct = (B <= 10)
        u64[1024] tile_q1
        u8[1024] tile_miss
        u64* tile_x
        u32* inverse
        u32* slots
        u64 word
        Py_ssize_t u
        int bad = 0
    if sc.ensureH(H) < 0:
        return -1
    inverse = sc.inverse

    if direct:
        ht_cap = <Py_ssize_t>1 << B
        if sc.ensureHT(ht_cap) < 0 or sc.ensureUniqueCap(ht_cap, 1) < 0:
            return -1
        slots = sc.ht_slots
        memset(slots, 0xFF, <size_t>ht_cap * sizeof(u32))
        for h0 in range(0, H, 1024):
            T = min(1024, H - h0)
            if missing:
                memset(tile_miss, 0, <size_t>T)
                bad |= hapla_pack_word_missing(g_ptr, H, 0, B, h0, T, tile_q1, NULL, tile_miss)
                for t in range(T):
                    h = h0 + t
                    if tile_miss[t]:
                        inverse[h] = EMPTY
                    else:
                        if first < 0:
                            first = h
                        H_obs += 1
                        word = tile_q1[t]
                        u = slots[word]
                        if u == EMPTY:
                            sc.X[U] = word
                            sc.w[U] = 1
                            slots[word] = <u32>U
                            inverse[h] = <u32>U
                            U += 1
                        else:
                            sc.w[u] += 1
                            inverse[h] = <u32>u
            else:
                bad |= hapla_pack_word_complete(g_ptr, H, 0, B, h0, T, tile_q1)
                if first < 0:
                    first = 0
                H_obs += T
                for t in range(T):
                    word = tile_q1[t]
                    u = slots[word]
                    if u == EMPTY:
                        sc.X[U] = word
                        sc.w[U] = 1
                        slots[word] = <u32>U
                        inverse[h0 + t] = <u32>U
                        U += 1
                    else:
                        sc.w[u] += 1
                        inverse[h0 + t] = <u32>u
        if bad:
            return -2
        out_U[0] = U
        out_H_obs[0] = H_obs
        out_first[0] = first
        return 0

    ht_cap = 512
    while ht_cap < 4096 and ht_cap < H:
        ht_cap <<= 1
    ht_shift = hashShift(ht_cap)
    if sc.ensureHT(ht_cap) < 0 or sc.ensureUniqueCap(ht_cap >> 1, Q) < 0:
        return -1
    memset(sc.ht_slots, 0xFF, <size_t>ht_cap * sizeof(u32))

    if Q == 1:
        for h0 in range(0, H, 1024):
            T = min(1024, H - h0)
            if missing:
                memset(tile_miss, 0, <size_t>T)
                bad |= hapla_pack_word_missing(g_ptr, H, 0, B, h0, T, tile_q1, NULL, tile_miss)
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
                if first < 0:
                    first = 0
                H_obs += T
                for t in range(T):
                    u = insertQ1(sc, tile_q1[t], 1, &U, &ht_cap, &ht_shift)
                    if u < 0:
                        return -1
                    inverse[h0 + t] = <u32>u
    else:
        tile_T = max(16, min(1024, 4096 // Q))
        if sc.ensureTile(tile_T * Q) < 0:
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
                    bad |= hapla_pack_word_missing(
                        g_ptr, H, j_beg, bits, h0, T, tile_q1, NULL, tile_miss
                    )
                    for t in range(T):
                        tile_x[t * Q + q] = tile_q1[t]
                for t in range(T):
                    h = h0 + t
                    if tile_miss[t]:
                        inverse[h] = EMPTY
                    else:
                        if first < 0:
                            first = h
                        H_obs += 1
                        u = insertMulti(sc, tile_x + t * Q, Q, 1, &U, &ht_cap, &ht_shift)
                        if u < 0:
                            return -1
                        inverse[h] = <u32>u
            else:
                for q in range(Q):
                    j_beg = q << 6
                    bits = min(64, B - j_beg)
                    bad |= hapla_pack_word_complete(g_ptr, H, j_beg, bits, h0, T, tile_q1)
                    for t in range(T):
                        tile_x[t * Q + q] = tile_q1[t]
                if first < 0:
                    first = 0
                H_obs += T
                for t in range(T):
                    u = insertMulti(sc, tile_x + t * Q, Q, 1, &U, &ht_cap, &ht_shift)
                    if u < 0:
                        return -1
                    inverse[h0 + t] = <u32>u
            h0 += tile_T
    if bad:
        return -2
    out_U[0] = U
    out_H_obs[0] = H_obs
    out_first[0] = first
    return 0


### Insert one short pattern (B <= 10) into the direct-mapped unique table
cdef inline u32 _insertDirect(
    ClusterScratch sc, u32* slots, u64 word, u32 weight, Py_ssize_t* U_ptr
) noexcept nogil:
    cdef u32 u = slots[word]
    if u == EMPTY:
        u = <u32>U_ptr[0]
        sc.X[u] = word
        sc.w[u] = weight
        slots[word] = u
        U_ptr[0] += 1
    else:
        sc.w[u] += weight
    return u


### Deduplicate a bit slice [offset, offset + B) from pre-packed (src, mask) on the fly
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
        Py_ssize_t h, start = offset >> 6, U = 0, H_obs = 0, first = -1
        int shift = <int>(offset & 63), ht_shift
        u64 tail = (<u64>1 << (B & 63)) - 1 if B & 63 else <u64>-1
        u64 word, mword
        Py_ssize_t ht_cap, u
        bint direct = (B <= 10)
        u32* inverse
        u32* slots
        u64* tmp_w
    if sc.ensureH(H) < 0:
        return -1
    inverse = sc.inverse

    if direct:
        ht_cap = <Py_ssize_t>1 << B
        if sc.ensureHT(ht_cap) < 0 or sc.ensureUniqueCap(ht_cap, 1) < 0:
            return -1
        slots = sc.ht_slots
        memset(slots, 0xFF, <size_t>ht_cap * sizeof(u32))
        if src_Q == 1:
            for h in range(H):
                if missing and ((mask_ptr[h] >> shift) & tail):
                    inverse[h] = EMPTY
                    continue
                if first < 0:
                    first = h
                H_obs += 1
                word = (src_ptr[h] >> shift) & tail
                inverse[h] = _insertDirect(sc, slots, word, 1, &U)
        else:
            for h in range(H):
                if missing and maskHasAny(mask_ptr + h * src_Q, src_Q, start, shift, tail, 1):
                    inverse[h] = EMPTY
                    continue
                if first < 0:
                    first = h
                H_obs += 1
                word = src_ptr[h * src_Q + start] >> shift
                if shift and start + 1 < src_Q:
                    word |= src_ptr[h * src_Q + start + 1] << (64 - shift)
                word &= tail
                inverse[h] = _insertDirect(sc, slots, word, 1, &U)
        out_U[0] = U
        out_H_obs[0] = H_obs
        out_first[0] = first
        return 0

    ht_cap = 512
    while ht_cap < 4096 and ht_cap < H:
        ht_cap <<= 1
    ht_shift = hashShift(ht_cap)
    if sc.ensureHT(ht_cap) < 0 or sc.ensureUniqueCap(ht_cap >> 1, Q) < 0:
        return -1
    memset(sc.ht_slots, 0xFF, <size_t>ht_cap * sizeof(u32))

    if Q == 1 and src_Q == 1:
        if missing:
            for h in range(H):
                mword = (mask_ptr[h] >> shift) & tail
                if mword:
                    inverse[h] = EMPTY
                    continue
                if first < 0:
                    first = h
                H_obs += 1
                word = (src_ptr[h] >> shift) & tail
                u = insertQ1(sc, word, 1, &U, &ht_cap, &ht_shift)
                if u < 0:
                    return -1
                inverse[h] = <u32>u
        else:
            first = 0
            H_obs = H
            for h in range(H):
                word = (src_ptr[h] >> shift) & tail
                u = insertQ1(sc, word, 1, &U, &ht_cap, &ht_shift)
                if u < 0:
                    return -1
                inverse[h] = <u32>u
    elif Q == 1:
        for h in range(H):
            if missing and maskHasAny(mask_ptr + h * src_Q, src_Q, start, shift, tail, 1):
                inverse[h] = EMPTY
                continue
            if first < 0:
                first = h
            H_obs += 1
            word = src_ptr[h * src_Q + start] >> shift
            if shift and start + 1 < src_Q:
                word |= src_ptr[h * src_Q + start + 1] << (64 - shift)
            word &= tail
            u = insertQ1(sc, word, 1, &U, &ht_cap, &ht_shift)
            if u < 0:
                return -1
            inverse[h] = <u32>u
    else:
        if sc.ensureTile(Q) < 0:
            return -1
        tmp_w = sc.tile_x
        for h in range(H):
            if missing and maskHasAny(mask_ptr + h * src_Q, src_Q, start, shift, tail, Q):
                inverse[h] = EMPTY
                continue
            if first < 0:
                first = h
            H_obs += 1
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
cdef int _validateClusterParams(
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
        Py_ssize_t U = 0, H_obs = 0, first = -1, h, stop, src_Q
        int K = 0, mode = 0, status = 0, max_iter
        u32 d_lim, n_min, inv
        u8[256] out_kept_buf
        u64[256] out_n_buf
        bint capped = False, exact = False, full
        const u64[:, ::1] src, mask
        const u64* src_ptr = NULL
        const u64* mask_ptr = NULL
        const u8* g_ptr = &G[0, 0] if B > 0 and H > 0 else NULL
        ClusterScratch sc = ClusterScratch() if scratch is None else scratch

    _validateClusterParams(B, H, alpha, min_freq, min_mac, K_max, n_iter)
    max_iter = int(n_iter)

    if packed is not None:
        src, mask, stop = packed
        src_Q = src.shape[1]
        if (
            offset < 0
            or offset + B > stop
            or src.shape[0] != H
            or src_Q != (stop + 63) >> 6
            or (missing and (mask.shape[0] != H or mask.shape[1] != src_Q))
        ):
            raise ValueError("Packed block and window dimensions differ")
        src_ptr = &src[0, 0]
        if missing:
            mask_ptr = &mask[0, 0]
        with nogil:
            status = dedupFromPacked(
                sc, src_ptr, mask_ptr, src_Q, H, B, Q, offset, missing, &U, &H_obs, &first
            )
    else:
        with nogil:
            status = packAndDedupDirect(sc, g_ptr, B, H, Q, missing, &U, &H_obs, &first)

    if status == -1:
        raise MemoryError("Cannot allocate clustering workspace")
    if status == -2:
        raise ValueError(
            "Expected binary GT (or 255 for missing). Complete-data flag must be valid"
        )

    if H_obs == 0:
        return dict(
            labels=np.full(H, 255, dtype=np.uint8),
            medians=np.empty((0, B), dtype=np.uint8),
            counts=np.empty((0, B), dtype=np.uint64),
            sizes=np.empty(0, dtype=np.uint64),
            stats=dict(missing=H, K=0, capped=False, exact=False),
        )
    if min_mac > H_obs:
        raise ValueError("Minimum cluster count exceeds the observed haplotypes in this window")
    n_min = <u32>max(int(min_mac), math.ceil(H_obs * min_freq))
    d_lim = <u32>max(1, math.ceil(alpha * B))

    cdef:
        u8[::1] labels = np.empty(H, dtype=np.uint8)
        u8* labels_ptr = &labels[0]
        u32* inverse
        u8* u_to_label
    with nogil:
        if sc.ensureBQ(B, Q, K_max) < 0:
            status = -1
        else:
            status = clusterUnique(
                sc,
                U,
                B,
                Q,
                H_obs,
                g_ptr + first,
                H,
                d_lim,
                n_min,
                K_max,
                max_iter,
                out_kept_buf,
                out_n_buf,
                &K,
                &mode,
                &capped,
                &exact,
            )
            if status == 0:
                full = H_obs == H
                inverse = sc.inverse
                u_to_label = sc.u_to_label
                if full:
                    if K == 1:
                        memset(labels_ptr, 0, <size_t>H)
                    else:
                        for h in range(H):
                            labels_ptr[h] = u_to_label[inverse[h]]
                else:
                    for h in range(H):
                        inv = inverse[h]
                        labels_ptr[h] = 255 if inv == EMPTY else u_to_label[inv]

    if status == -1:
        raise MemoryError("Cannot allocate clustering workspace")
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
            exportClusterOutput(
                sc, B, Q, K, mode, out_kept_buf, out_n_buf, &R_out[0, 0], &C_out[0, 0]
            )
            memcpy(&n_out[0], out_n_buf, <size_t>K * sizeof(u64))

    return dict(
        labels=np.asarray(labels),
        medians=np.asarray(R_out),
        counts=np.asarray(C_out),
        sizes=np.asarray(n_out),
        stats=dict(missing=H - H_obs, K=K, capped=bool(capped), exact=bool(exact)),
    )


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
    Py_ssize_t B,
    Py_ssize_t K,
    u64 total,
    u64 lost,
    const u8* R,
    const u64* C,
    const u64* n,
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
            B,
            K,
            total,
            lost,
            &R[0, 0] if K else NULL,
            &C[0, 0] if K else NULL,
            &n[0] if K else NULL,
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
        Py_ssize_t ht_cap, tile_T, u, miss_cap
        int ht_shift, bad = 0
        u64[1024] tile_q1
        u64[1024] tile_m1
        u8[1024] tile_miss
        u64* tile_x
        u64* tile_m = NULL
        u32* root_inv
        u64* miss_X
        u64* miss_M

    if sc.ensureRoot(H, min(H, 1024), Q_root) < 0:
        return -1
    root_inv = sc.root_inv

    ht_cap = 512
    while ht_cap < 4096 and ht_cap < H:
        ht_cap <<= 1
    ht_shift = hashShift(ht_cap)
    if sc.ensureHT(ht_cap) < 0 or sc.ensureUniqueCap(ht_cap >> 1, Q_root) < 0:
        return -1
    memset(sc.ht_slots, 0xFF, <size_t>ht_cap * sizeof(u32))

    miss_cap = 0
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
                for t in range(T):
                    h = h0 + t
                    if tile_miss[t]:
                        root_inv[h] = EMPTY
                        if H_miss >= miss_cap:
                            miss_cap = max(64, miss_cap << 1)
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
                bad |= hapla_pack_word_complete(g_ptr, H, 0, B_root, h0, T, tile_q1)
                if first_c < 0:
                    first_c = 0
                for t in range(T):
                    u = insertQ1(sc, tile_q1[t], 1, &U, &ht_cap, &ht_shift)
                    if u < 0:
                        return -1
                    root_inv[h0 + t] = <u32>u
    else:
        tile_T = max(16, min(1024, 4096 // Q_root))
        if sc.ensureTile(tile_T * Q_root * (2 if missing else 1)) < 0:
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
                    bad |= hapla_pack_word_missing(
                        g_ptr, H, j_beg, bits, h0, T, tile_q1, tile_m1, tile_miss
                    )
                    for t in range(T):
                        tile_x[t * Q_root + q] = tile_q1[t]
                        tile_m[t * Q_root + q] = tile_m1[t]
                for t in range(T):
                    h = h0 + t
                    if tile_miss[t]:
                        root_inv[h] = EMPTY
                        if H_miss >= miss_cap:
                            miss_cap = max(64, miss_cap << 1)
                            if sc.ensureMiss(miss_cap, Q_root) < 0:
                                return -1
                        sc.miss_idx[H_miss] = <u32>h
                        miss_X = sc.miss_X
                        miss_M = sc.miss_M
                        memcpy(
                            miss_X + H_miss * Q_root,
                            tile_x + t * Q_root,
                            <size_t>Q_root * sizeof(u64),
                        )
                        memcpy(
                            miss_M + H_miss * Q_root,
                            tile_m + t * Q_root,
                            <size_t>Q_root * sizeof(u64),
                        )
                        H_miss += 1
                    else:
                        if first_c < 0:
                            first_c = h
                        u = insertMulti(sc, tile_x + t * Q_root, Q_root, 1, &U, &ht_cap, &ht_shift)
                        if u < 0:
                            return -1
                        root_inv[h] = <u32>u
            else:
                for q in range(Q_root):
                    j_beg = q << 6
                    bits = min(64, B_root - j_beg)
                    bad |= hapla_pack_word_complete(g_ptr, H, j_beg, bits, h0, T, tile_q1)
                    for t in range(T):
                        tile_x[t * Q_root + q] = tile_q1[t]
                if first_c < 0:
                    first_c = 0
                for t in range(T):
                    u = insertMulti(sc, tile_x + t * Q_root, Q_root, 1, &U, &ht_cap, &ht_shift)
                    if u < 0:
                        return -1
                    root_inv[h0 + t] = <u32>u
            h0 += tile_T

    if bad:
        return -2

    if sc.ensureRoot(H, max(1, U), Q_root) < 0:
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


### Fit one adaptive child [beg, end) from the deduplicated root block without expanding labels
cdef object fitAdaptiveChild(
    ClusterScratch sc,
    const u8* g_ptr,
    Py_ssize_t H,
    Py_ssize_t Q_root,
    Py_ssize_t U_root,
    Py_ssize_t H_miss,
    Py_ssize_t first_complete,
    Py_ssize_t beg,
    Py_ssize_t end,
    double alpha,
    double min_freq,
    u64 min_mac,
    int K_max,
    int n_iter,
):
    cdef:
        Py_ssize_t B = end - beg, Q = (B + 63) >> 6, start = beg >> 6
        int shift = <int>(beg & 63), ht_shift, K = 0, mode = 0, status = 0
        u64 tail = (<u64>1 << (B & 63)) - 1 if B & 63 else <u64>-1
        Py_ssize_t U = 0, H_obs = 0, first = first_complete, u, m, ht_cap, cu
        u64 word, mword, lost = 0
        u8[256] out_kept_buf
        u64[256] out_n_buf
        u32 d_lim, n_min, mc
        bint capped = False, exact = False, direct = (B <= 10)
        u32* slots
        u64* tmp_w
        double cost = 0.0
        u8[::1] r_lbl
        u8[::1] m_lbl
        u8* r_lbl_ptr = NULL
        u8* m_lbl_ptr = NULL
        u8[:, ::1] R_out
        u64[:, ::1] C_out
        u64[::1] n_out

    with nogil:
        if U_root + H_miss == 0:
            H_obs = 0
        else:
            if direct:
                ht_cap = <Py_ssize_t>1 << B
                if sc.ensureHT(ht_cap) < 0 or sc.ensureUniqueCap(ht_cap, 1) < 0:
                    status = -1
                else:
                    slots = sc.ht_slots
                    memset(slots, 0xFF, <size_t>ht_cap * sizeof(u32))
                    if Q_root == 1:
                        for u in range(U_root):
                            word = (sc.root_X[u] >> shift) & tail
                            H_obs += sc.root_w[u]
                            sc.root_to_child[u] = _insertDirect(sc, slots, word, sc.root_w[u], &U)
                        for m in range(H_miss):
                            mword = (sc.miss_M[m] >> shift) & tail
                            if mword:
                                sc.miss_to_child[m] = EMPTY
                                lost += <u64>B - hapla_popcount(mword)
                            else:
                                if first < 0 or sc.miss_idx[m] < first:
                                    first = sc.miss_idx[m]
                                H_obs += 1
                                word = (sc.miss_X[m] >> shift) & tail
                                sc.miss_to_child[m] = _insertDirect(sc, slots, word, 1, &U)
                    else:
                        for u in range(U_root):
                            word = sc.root_X[u * Q_root + start] >> shift
                            if shift and start + 1 < Q_root:
                                word |= sc.root_X[u * Q_root + start + 1] << (64 - shift)
                            word &= tail
                            H_obs += sc.root_w[u]
                            sc.root_to_child[u] = _insertDirect(sc, slots, word, sc.root_w[u], &U)
                        for m in range(H_miss):
                            mc = maskCount(sc.miss_M + m * Q_root, Q_root, start, shift, tail, 1)
                            if mc:
                                sc.miss_to_child[m] = EMPTY
                                lost += <u64>(B - mc)
                            else:
                                if first < 0 or sc.miss_idx[m] < first:
                                    first = sc.miss_idx[m]
                                H_obs += 1
                                word = sc.miss_X[m * Q_root + start] >> shift
                                if shift and start + 1 < Q_root:
                                    word |= sc.miss_X[m * Q_root + start + 1] << (64 - shift)
                                word &= tail
                                sc.miss_to_child[m] = _insertDirect(sc, slots, word, 1, &U)
            else:
                ht_cap = 256
                while ht_cap < 4096 and ht_cap < (U_root + H_miss) * 2:
                    ht_cap <<= 1
                ht_shift = hashShift(ht_cap)
                if sc.ensureHT(ht_cap) < 0 or sc.ensureUniqueCap(ht_cap >> 1, Q) < 0:
                    status = -1
                else:
                    memset(sc.ht_slots, 0xFF, <size_t>ht_cap * sizeof(u32))
                    if Q == 1 and Q_root == 1:
                        for u in range(U_root):
                            word = (sc.root_X[u] >> shift) & tail
                            H_obs += sc.root_w[u]
                            cu = insertQ1(sc, word, sc.root_w[u], &U, &ht_cap, &ht_shift)
                            if cu < 0:
                                status = -1
                                break
                            sc.root_to_child[u] = <u32>cu
                        if status == 0:
                            for m in range(H_miss):
                                mword = (sc.miss_M[m] >> shift) & tail
                                if mword:
                                    sc.miss_to_child[m] = EMPTY
                                    lost += <u64>B - hapla_popcount(mword)
                                else:
                                    if first < 0 or sc.miss_idx[m] < first:
                                        first = sc.miss_idx[m]
                                    H_obs += 1
                                    word = (sc.miss_X[m] >> shift) & tail
                                    cu = insertQ1(sc, word, 1, &U, &ht_cap, &ht_shift)
                                    if cu < 0:
                                        status = -1
                                        break
                                    sc.miss_to_child[m] = <u32>cu
                    elif Q == 1:
                        for u in range(U_root):
                            word = sc.root_X[u * Q_root + start] >> shift
                            if shift and start + 1 < Q_root:
                                word |= sc.root_X[u * Q_root + start + 1] << (64 - shift)
                            word &= tail
                            H_obs += sc.root_w[u]
                            cu = insertQ1(sc, word, sc.root_w[u], &U, &ht_cap, &ht_shift)
                            if cu < 0:
                                status = -1
                                break
                            sc.root_to_child[u] = <u32>cu
                        if status == 0:
                            for m in range(H_miss):
                                mc = maskCount(
                                    sc.miss_M + m * Q_root, Q_root, start, shift, tail, 1
                                )
                                if mc:
                                    sc.miss_to_child[m] = EMPTY
                                    lost += <u64>(B - mc)
                                else:
                                    if first < 0 or sc.miss_idx[m] < first:
                                        first = sc.miss_idx[m]
                                    H_obs += 1
                                    word = sc.miss_X[m * Q_root + start] >> shift
                                    if shift and start + 1 < Q_root:
                                        word |= sc.miss_X[m * Q_root + start + 1] << (64 - shift)
                                    word &= tail
                                    cu = insertQ1(sc, word, 1, &U, &ht_cap, &ht_shift)
                                    if cu < 0:
                                        status = -1
                                        break
                                    sc.miss_to_child[m] = <u32>cu
                    else:
                        if sc.ensureTile(Q) < 0:
                            status = -1
                        else:
                            tmp_w = sc.tile_x
                            for u in range(U_root):
                                sliceWords(
                                    sc.root_X + u * Q_root, Q_root, start, shift, tail, Q, tmp_w
                                )
                                H_obs += sc.root_w[u]
                                cu = insertMulti(sc, tmp_w, Q, sc.root_w[u], &U, &ht_cap, &ht_shift)
                                if cu < 0:
                                    status = -1
                                    break
                                sc.root_to_child[u] = <u32>cu
                            if status == 0:
                                for m in range(H_miss):
                                    mc = maskCount(
                                        sc.miss_M + m * Q_root, Q_root, start, shift, tail, Q
                                    )
                                    if mc:
                                        sc.miss_to_child[m] = EMPTY
                                        lost += <u64>(B - mc)
                                    else:
                                        if first < 0 or sc.miss_idx[m] < first:
                                            first = sc.miss_idx[m]
                                        H_obs += 1
                                        sliceWords(
                                            sc.miss_X + m * Q_root,
                                            Q_root,
                                            start,
                                            shift,
                                            tail,
                                            Q,
                                            tmp_w,
                                        )
                                        cu = insertMulti(sc, tmp_w, Q, 1, &U, &ht_cap, &ht_shift)
                                        if cu < 0:
                                            status = -1
                                            break
                                        sc.miss_to_child[m] = <u32>cu
    if status == -1:
        raise MemoryError("Cannot allocate adaptive workspace")

    if 0 < H_obs and <u64>H_obs < min_mac:
        return None

    if H_obs == 0:
        cost = codeLengthFromCounts(B, 0, 0, lost, NULL, NULL, NULL)
        return (
            cost,
            int(lost),
            beg,
            end,
            None,
            None,
            np.empty((0, B), dtype=np.uint8),
            np.empty((0, B), dtype=np.uint64),
            np.empty(0, dtype=np.uint64),
            dict(missing=H, K=0, capped=False, exact=False),
        )

    n_min = <u32>max(int(min_mac), math.ceil(H_obs * min_freq))
    d_lim = <u32>max(1, math.ceil(alpha * B))

    r_lbl = np.empty(U_root, dtype=np.uint8)
    m_lbl = np.empty(H_miss, dtype=np.uint8)
    if U_root > 0:
        r_lbl_ptr = &r_lbl[0]
    if H_miss > 0:
        m_lbl_ptr = &m_lbl[0]

    with nogil:
        if sc.ensureBQ(B, Q, K_max) < 0:
            status = -1
        else:
            status = clusterUnique(
                sc,
                U,
                B,
                Q,
                H_obs,
                g_ptr + beg * H + first,
                H,
                d_lim,
                n_min,
                K_max,
                n_iter,
                out_kept_buf,
                out_n_buf,
                &K,
                &mode,
                &capped,
                &exact,
            )
            if status == 0:
                cost = codeLengthFromCluster(
                    sc, B, Q, K, mode, <u64>H_obs, lost, out_kept_buf, out_n_buf
                )
                for u in range(U_root):
                    r_lbl_ptr[u] = sc.u_to_label[sc.root_to_child[u]]
                for m in range(H_miss):
                    cu = sc.miss_to_child[m]
                    m_lbl_ptr[m] = 255 if cu == EMPTY else sc.u_to_label[cu]

    if status == -1:
        raise MemoryError("Cannot allocate adaptive workspace")
    if status == 1:
        raise RuntimeError(f"Growth did not converge within {n_iter} iterations")
    if status == 2:
        raise RuntimeError(f"Pruning did not converge within {n_iter} iterations")

    R_out = np.empty((K, B), dtype=np.uint8)
    C_out = np.empty((K, B), dtype=np.uint64)
    n_out = np.empty(K, dtype=np.uint64)
    if K > 0:
        with nogil:
            exportClusterOutput(
                sc, B, Q, K, mode, out_kept_buf, out_n_buf, &R_out[0, 0], &C_out[0, 0]
            )
            memcpy(&n_out[0], out_n_buf, <size_t>K * sizeof(u64))

    return (
        cost,
        int(lost),
        beg,
        end,
        np.asarray(r_lbl),
        np.asarray(m_lbl),
        np.asarray(R_out),
        np.asarray(C_out),
        np.asarray(n_out),
        dict(missing=H - H_obs, K=K, capped=bool(capped), exact=bool(exact)),
    )


### Select optimal adaptive partition with root-level deduplication and deferred label expansion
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
        Py_ssize_t U_root = 0, H_miss = 0, first_c = -1, h, m, beg_i, end_i
        int status = 0, max_iter
        ClusterScratch sc = ClusterScratch() if scratch is None else scratch
        const u8* g_ptr = &G[0, 0] if B_root > 0 and H > 0 else NULL
        u8[::1] labels
        const u8[::1] r_lbl
        const u8[::1] m_lbl
        u8* labels_ptr
        const u8* r_ptr
        const u8* m_ptr
        u32* root_inv
        u32* miss_idx
        u32 inv
    _validateClusterParams(B_root, H, alpha, min_freq, min_mac, K_max, n_iter)
    max_iter = int(n_iter)
    if minimum < 1 or len(pos) != B_root:
        raise ValueError("Adaptive bounds require positive minimum and matching variant positions")

    with nogil:
        status = buildAdaptiveRoot(
            sc, g_ptr, B_root, H, Q_root, missing, &U_root, &H_miss, &first_c
        )
    if status == -1:
        raise MemoryError("Cannot allocate adaptive workspace")
    if status == -2:
        raise ValueError(
            "Expected binary GT (or 255 for missing). Complete-data flag must be valid"
        )

    cdef u64 min_mac_u = <u64>(H + 1) if min_mac > H else <u64>int(min_mac)
    fits = 0

    # Recursively partition adaptive interval
    def solve(Py_ssize_t beg, Py_ssize_t end):
        nonlocal fits
        cdef Py_ssize_t B = end - beg, mid
        cand = fitAdaptiveChild(
            sc, g_ptr, H, Q_root, U_root, H_miss, first_c, beg, end,
            alpha, min_freq, min_mac_u, K_max, max_iter,
        )
        cost = lost = float("inf")
        if cand is not None:
            fits += 1
            cost, lost = cand[0], cand[1]
            info = cand[9]
            if info["missing"] == 0 and info["exact"] and info["K"] == 1:
                return cost, lost, [cand]
        if B >= 2 * minimum:
            mid = beg + (B >> 1)
            lc, ll, left = solve(beg, mid)
            rc, rl, right = solve(mid, end)
            if left and right and (cand is None or (cost, lost) > (lc + rc, ll + rl)):
                return lc + rc, ll + rl, left + right
        return cost, lost, [cand] if cand is not None else []

    total_cost, total_lost, chosen = solve(0, B_root)
    if not chosen:
        raise ValueError("Minimum cluster count exceeds the observed haplotypes in this window")

    results = []
    root_inv = sc.root_inv
    miss_idx = sc.miss_idx
    for item in chosen:
        _, _, beg, end, r_arr, m_arr, R_out, C_out, n_out, info = item
        beg_i = beg
        end_i = end
        if r_arr is None:
            labels_np = np.full(H, 255, dtype=np.uint8)
        elif info["missing"] == 0 and info["K"] == 1:
            labels_np = np.zeros(H, dtype=np.uint8)
        else:
            labels = np.empty(H, dtype=np.uint8)
            labels_ptr = &labels[0]
            r_lbl = r_arr
            m_lbl = m_arr
            r_ptr = &r_lbl[0] if U_root > 0 else NULL
            m_ptr = &m_lbl[0] if H_miss > 0 else NULL
            with nogil:
                if H_miss == 0:
                    for h in range(H):
                        labels_ptr[h] = r_ptr[root_inv[h]]
                else:
                    for h in range(H):
                        inv = root_inv[h]
                        if inv != EMPTY:
                            labels_ptr[h] = r_ptr[inv]
                    for m in range(H_miss):
                        labels_ptr[miss_idx[m]] = m_ptr[m]
            labels_np = np.asarray(labels)
        results.append(
            dict(
                labels=labels_np,
                medians=R_out,
                counts=C_out,
                sizes=n_out,
                stats=info,
                window=(
                    meta[0] + beg_i,
                    meta[1],
                    int(pos[beg_i]),
                    int(pos[end_i - 1]),
                    end_i - beg_i,
                ),
            )
        )
    return total_cost, total_lost, results, fits


### Score medians under clipped within-cluster allele frequencies (exact j-order sum)
def likelihoods(const u8[:, ::1] R, const u64[:, ::1] C, const u64[::1] n):
    cdef:
        Py_ssize_t K = R.shape[0], B = R.shape[1], a, b, j
        u64 nb, half, c_val, minor
        double p, l_min, l_max, o_j, z_j
        double[256] acc_stack
        u8[16384] rt_stack
        double* acc = NULL
        u8* rt = NULL
        bint alloc_acc = False, alloc_rt = False
    if C.shape[0] != K or C.shape[1] != B or n.shape[0] != K:
        raise ValueError("Median and count dimensions differ")
    cdef float[:, ::1] result = np.empty((K, K), dtype=np.float32)
    cdef int err = 0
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
    if B * K <= 16384:
        rt = rt_stack
    else:
        rt = <u8*>malloc(<size_t>(B * K))
        if rt == NULL:
            if alloc_acc:
                free(acc)
            raise MemoryError("Cannot allocate transposed medians")
        alloc_rt = True
    try:
        with nogil:
            for a in range(K):
                for j in range(B):
                    rt[j * K + a] = R[a, j]
            for b in range(K):
                memset(acc, 0, <size_t>K * sizeof(double))
                nb = n[b]
                half = nb >> 1
                for j in range(B):
                    c_val = C[b, j]
                    minor = c_val if c_val <= nb - c_val else nb - c_val
                    if minor == 0:
                        l_min = LOG_1E5
                        l_max = LOG_1M1E5
                    else:
                        p = <double>minor / <double>nb
                        if p <= 1e-5:
                            l_min = LOG_1E5
                            l_max = LOG_1M1E5
                        else:
                            l_min = log(p)
                            l_max = log(1.0 - p)
                    if c_val > half:
                        o_j, z_j = l_max, l_min
                    else:
                        o_j, z_j = l_min, l_max
                    hapla_lik_accum(acc, rt + j * K, K, o_j, z_j)
                for a in range(K):
                    result[a, b] = <float>acc[a]
    finally:
        if alloc_acc:
            free(acc)
        if alloc_rt:
            free(rt)
    return np.asarray(result)


### Encode diploid cluster dosages into a caller-provided SNP-major PLINK buffer
cdef void _plinkEncode(
    const u8* lbl_ptr,
    Py_ssize_t N,
    int K,
    Py_ssize_t row_bytes,
    bint any_miss,
    u8* res_ptr,
) noexcept nogil:
    cdef:
        Py_ssize_t i, k, bi
        u8 a, b, code, byte_val, tail
        int sh, rem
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
            if a == b:
                res_ptr[<Py_ssize_t>a * row_bytes + bi] ^= <u8>(3 << sh)
            else:
                res_ptr[<Py_ssize_t>a * row_bytes + bi] ^= <u8>(1 << sh)
                res_ptr[<Py_ssize_t>b * row_bytes + bi] ^= <u8>(1 << sh)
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
            if a == b:
                res_ptr[<Py_ssize_t>a * row_bytes + bi] ^= <u8>(3 << sh)
            else:
                res_ptr[<Py_ssize_t>a * row_bytes + bi] ^= <u8>(1 << sh)
                res_ptr[<Py_ssize_t>b * row_bytes + bi] ^= <u8>(1 << sh)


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
            _plinkEncode(&labels[0], N, K, row_bytes, any_miss, &out[0, 0])
    if bad:
        raise ValueError("Invalid haplotype cluster assignment")


### Reusable per-worker prediction scratch with O(1)-reset generation lookup tables
cdef class PredictScratch:
    cdef:
        u64* X
        u64* R
        u8* miss
        uint16_t* dir_gen
        u8* dir_val
        u32* ht_gv
        u64* ht_key
        u32* ht_idx
        u32[256] pop_R
        u8[256] act_idx
        Py_ssize_t cap_x
        Py_ssize_t cap_r
        Py_ssize_t cap_h
        uint16_t cur_dir_gen
        u32 cur_ht_gen

    ### Initialize prediction scratch pointers and cluster index map
    def __cinit__(self):
        cdef int k
        self.X = NULL
        self.R = NULL
        self.miss = NULL
        self.dir_gen = NULL
        self.dir_val = NULL
        self.ht_gv = NULL
        self.ht_key = NULL
        self.ht_idx = NULL
        self.cap_x = 0
        self.cap_r = 0
        self.cap_h = 0
        self.cur_dir_gen = 0
        self.cur_ht_gen = 0
        for k in range(256):
            self.act_idx[k] = <u8>k

    ### Release prediction scratch buffers
    def __dealloc__(self):
        free(self.X)
        free(self.R)
        free(self.miss)
        free(self.dir_gen)
        free(self.dir_val)
        free(self.ht_gv)
        free(self.ht_key)
        free(self.ht_idx)

    ### Ensure packed haplotype, median, and missing-flag capacities
    cdef int ensure(
        self,
        Py_ssize_t x_words,
        Py_ssize_t r_words,
        Py_ssize_t H,
        bint need_miss,
    ) noexcept nogil:
        cdef void* p
        if x_words > self.cap_x:
            p = realloc(self.X, <size_t>x_words * sizeof(u64))
            if p == NULL:
                return -1
            self.X = <u64*>p
            self.cap_x = x_words
        if r_words > self.cap_r:
            p = realloc(self.R, <size_t>r_words * sizeof(u64))
            if p == NULL:
                return -1
            self.R = <u64*>p
            self.cap_r = r_words
        if need_miss and H > self.cap_h:
            p = realloc(self.miss, <size_t>H)
            if p == NULL:
                return -1
            self.miss = <u8*>p
            self.cap_h = H
        return 0

    ### Allocate 16-bit direct-mapped lookup table on first use
    cdef int ensureDirect(self) noexcept nogil:
        if self.dir_gen == NULL:
            self.dir_gen = <uint16_t*>malloc(65536 * sizeof(uint16_t))
            self.dir_val = <u8*>malloc(65536)
            if self.dir_gen == NULL or self.dir_val == NULL:
                free(self.dir_gen)
                free(self.dir_val)
                self.dir_gen = NULL
                self.dir_val = NULL
                return -1
            memset(self.dir_gen, 0, 65536 * sizeof(uint16_t))
            self.cur_dir_gen = 0
        return 0

    ### Allocate single-word hash lookup table on first use
    cdef int ensureHashQ1(self) noexcept nogil:
        if self.ht_gv == NULL:
            self.ht_gv = <u32*>malloc(16384 * sizeof(u32))
            if self.ht_gv == NULL:
                return -1
            memset(self.ht_gv, 0, 16384 * sizeof(u32))
            self.cur_ht_gen = 0
        if self.ht_key == NULL:
            self.ht_key = <u64*>malloc(16384 * sizeof(u64))
            if self.ht_key == NULL:
                return -1
        return 0

    ### Allocate multiword hash lookup table on first use
    cdef int ensureHashMulti(self) noexcept nogil:
        if self.ht_gv == NULL:
            self.ht_gv = <u32*>malloc(16384 * sizeof(u32))
            if self.ht_gv == NULL:
                return -1
            memset(self.ht_gv, 0, 16384 * sizeof(u32))
            self.cur_ht_gen = 0
        if self.ht_idx == NULL:
            self.ht_idx = <u32*>malloc(16384 * sizeof(u32))
            if self.ht_idx == NULL:
                return -1
        return 0


### Core GIL-free nearest-median prediction into a preallocated label buffer
cdef Py_ssize_t _predictInto(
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
        int bad = 0, mem_err = 0
        u64[64] tile_x
        u8* miss_ptr = NULL
        u64* x_ptr
        u64* r_ptr

    if sc.ensure(H * Q, max(<Py_ssize_t>1, K * Q), H, missing) != 0:
        out_mem[0] = 1
        return 0
    x_ptr = sc.X
    r_ptr = sc.R
    if missing:
        miss_ptr = sc.miss
        memset(miss_ptr, 0, <size_t>H)
    if Q == 1:
        h0 = 0
        while h0 < H:
            T = min(<Py_ssize_t>64, H - h0)
            if missing:
                if hapla_pack_word_missing(g_ptr, H, 0, B, h0, T, x_ptr + h0, NULL, miss_ptr + h0):
                    bad = 1
                    break
            else:
                if hapla_pack_word_complete(g_ptr, H, 0, B, h0, T, x_ptr + h0):
                    bad = 1
                    break
            h0 += T
    else:
        h0 = 0
        while h0 < H and not bad:
            T = min(<Py_ssize_t>64, H - h0)
            for q in range(Q):
                j_beg = q << 6
                bits = min(<Py_ssize_t>64, B - j_beg)
                if missing:
                    if hapla_pack_word_missing(
                        g_ptr, H, j_beg, bits, h0, T, tile_x, NULL, miss_ptr + h0
                    ):
                        bad = 1
                        break
                else:
                    if hapla_pack_word_complete(g_ptr, H, j_beg, bits, h0, T, tile_x):
                        bad = 1
                        break
                for t in range(T):
                    x_ptr[(h0 + t) * Q + q] = tile_x[t]
            h0 += T

    if not bad and K > 0:
        if hapla_pack_medians(m_ptr, K, B, Q, r_ptr):
            bad = 1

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
        elif B <= 16 and H >= 64:
            if sc.ensureDirect() != 0:
                mem_err = 1
            else:
                sc.cur_dir_gen = <uint16_t>(sc.cur_dir_gen + 1)
                if sc.cur_dir_gen == 0:
                    memset(sc.dir_gen, 0, 65536 * sizeof(uint16_t))
                    sc.cur_dir_gen = 1
                n_miss = hapla_predict_direct_b16(
                    x_ptr, miss_ptr, r_ptr, sc.act_idx, <int>K, H, <u32>B,
                    sc.dir_gen, sc.dir_val, sc.cur_dir_gen, lbl_ptr,
                )
        elif H >= 64 and H < <Py_ssize_t>0x7FFFFFFF and K >= 4:
            if Q == 1:
                if sc.ensureHashQ1() != 0:
                    mem_err = 1
                else:
                    sc.cur_ht_gen = (sc.cur_ht_gen + 1) & 0xFFFFFFu
                    if sc.cur_ht_gen == 0:
                        memset(sc.ht_gv, 0, 16384 * sizeof(u32))
                        sc.cur_ht_gen = 1
                    n_miss = hapla_predict_hashed_q1(
                        x_ptr, miss_ptr, r_ptr, sc.act_idx, <int>K, H, <u32>B,
                        sc.ht_gv, sc.ht_key, sc.cur_ht_gen, lbl_ptr,
                    )
            else:
                if sc.ensureHashMulti() != 0:
                    mem_err = 1
                else:
                    sc.cur_ht_gen = (sc.cur_ht_gen + 1) & 0xFFFFFFu
                    if sc.cur_ht_gen == 0:
                        memset(sc.ht_gv, 0, 16384 * sizeof(u32))
                        sc.cur_ht_gen = 1
                    if Q == 2:
                        n_miss = hapla_predict_hashed_q2(
                            x_ptr, miss_ptr, r_ptr, sc.act_idx, <int>K, H, <u32>B,
                            sc.ht_gv, sc.ht_idx, sc.cur_ht_gen, lbl_ptr,
                        )
                    else:
                        if Q > 16:
                            hapla_pop_rows(r_ptr, sc.pop_R, K, Q)
                        n_miss = hapla_predict_hashed_multi(
                            x_ptr, miss_ptr, r_ptr, sc.pop_R, sc.act_idx, <int>K, H, Q, <u32>B,
                            sc.ht_gv, sc.ht_idx, sc.cur_ht_gen, lbl_ptr,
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
        const u8* g_ptr = &G[0, 0] if B > 0 and H > 0 else NULL
        const u8* m_ptr = &medians[0, 0] if K > 0 and B > 0 else NULL
        PredictScratch sc
    if B < 1 or B >= 2**32 - 1 or H < 1 or out.shape[0] != H or medians.shape[1] != B or K > 255:
        raise ValueError("Invalid prediction genotype/median dimensions")
    sc = scratch if scratch is not None else PredictScratch()
    with nogil:
        n_miss = _predictInto(g_ptr, m_ptr, B, H, K, missing, sc, &out[0], &bad, &mem_err)
    if mem_err:
        raise MemoryError("Cannot allocate prediction scratch buffers")
    if bad:
        raise ValueError("Prediction requires binary medians and binary or missing GT")
    return n_miss
