# cython: language_level=3
# cython: boundscheck=False, wraparound=False, initializedcheck=False
"""Native HTSlib VCF/BCF I/O and deconvolution path/support kernels."""

__author__ = "Jonas Meisner"

import os

import numpy as np

from libc.stdint cimport int8_t, int16_t, int32_t, int64_t, uint8_t, uint16_t, uint32_t
from libc.stdlib cimport free, malloc
from libc.string cimport memcpy, memset, strlen

from hapla._simd cimport hapla_has_avx2


cdef extern from "htslib/kstring.h" nogil:
    ctypedef struct kstring_t:
        size_t l
        size_t m
        char* s

cdef extern from "htslib/thread_pool.h" nogil:
    ctypedef struct hts_tpool:
        pass
    hts_tpool* hts_tpool_init(int)
    void hts_tpool_destroy(hts_tpool*)

cdef extern from "htslib/hts.h" nogil:
    ctypedef struct htsFile:
        pass
    ctypedef struct htsThreadPool:
        hts_tpool* pool
        int qsize
    enum hts_fmt_option:
        HTS_OPT_THREAD_POOL
    htsFile* hts_open(const char*, const char*)
    int hts_close(htsFile*)
    int hts_check_EOF(htsFile*)
    int hts_set_threads(htsFile*, int)
    int hts_set_opt(htsFile*, hts_fmt_option, ...)
    const char* hts_version()

cdef extern from "htslib/vcf.h" nogil:
    ctypedef struct bcf_hdr_t:
        char** samples
        int32_t[3] n
    ctypedef struct bcf_fmt_t:
        int id
        int n
        int size
        int type
        uint8_t* p
        uint32_t p_len
    ctypedef struct bcf_dec_t:
        char** allele
    ctypedef struct bcf1_t:
        int64_t pos
        int32_t rid
        uint32_t n_allele
        uint32_t n_sample
        int errcode
        bcf_dec_t d
    bcf_hdr_t* bcf_hdr_read(htsFile*)
    bcf_hdr_t* bcf_hdr_dup(const bcf_hdr_t*)
    bcf_hdr_t* bcf_hdr_subset(const bcf_hdr_t*, int, char* const*, int*)
    void bcf_hdr_destroy(bcf_hdr_t*)
    int bcf_hdr_add_sample(bcf_hdr_t*, const char*)
    int bcf_hdr_append(bcf_hdr_t*, const char*)
    int bcf_hdr_sync(bcf_hdr_t*)
    void bcf_hdr_remove(bcf_hdr_t*, int, const char*)
    int bcf_hdr_write(htsFile*, bcf_hdr_t*)
    int bcf_hdr_nsamples(const bcf_hdr_t*)
    const char* bcf_hdr_id2name(const bcf_hdr_t*, int)
    int bcf_hdr_id2int(const bcf_hdr_t*, int, const char*)
    int bcf_hdr_idinfo_exists(const bcf_hdr_t*, int, int)
    bcf1_t* bcf_init()
    void bcf_destroy(bcf1_t*)
    int bcf_read(htsFile*, bcf_hdr_t*, bcf1_t*)
    int vcf_parse(kstring_t*, const bcf_hdr_t*, bcf1_t*)
    int bcf_unpack(bcf1_t*, int)
    bcf_fmt_t* bcf_get_fmt_id(bcf1_t*, int)
    int bcf_get_genotypes(const bcf_hdr_t*, bcf1_t*, int32_t**, int*)
    int BCF_BT_INT8
    int BCF_DT_CTG
    int BCF_DT_ID
    int BCF_HL_FMT
    int BCF_UN_STR


cdef extern from *:
    r"""
    #include <math.h>
    #include <pthread.h>
    #include <stdint.h>
    #include <stdio.h>
    #include <stdlib.h>
    #include <string.h>
    #ifdef _OPENMP
    #include <omp.h>
    #endif
    #include "htslib/hts.h"
    #include "htslib/vcf.h"
    #include <sys/mman.h>
    #include <sys/stat.h>
    #if !defined(__BYTE_ORDER__) || __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
    #define HAPLA_VCF_LE 1
    #else
    #define HAPLA_VCF_LE 0
    #endif

    typedef void (*hapla_pfor_fn)(int tid, int nt, void *ctx);

    typedef struct {
        hapla_pfor_fn fn;
        void *ctx;
        int tid;
        int nt;
    } hapla_ptask_t;

    static void *hapla_pthread_trampoline(void *arg) {
        hapla_ptask_t *t = (hapla_ptask_t *)arg;
        t->fn(t->tid, t->nt, t->ctx);
        return NULL;
    }

    static inline int hapla_clamp_threads(int req, int use_omp) {
        int nt = req > 1 ? req : 1;
        if (use_omp) {
            #ifdef _OPENMP
            int cap = omp_get_max_threads();
            int lim = omp_get_thread_limit();
            if (lim > 0 && lim < cap) cap = lim;
            if (cap < 1) cap = 1;
            if (nt > cap) nt = cap;
            #else
            nt = 1;
            #endif
        }
        if (nt > 256) nt = 256;
        return nt < 1 ? 1 : nt;
    }

    static void hapla_pfor(int nt, hapla_pfor_fn fn, void *ctx) {
        if (nt <= 1) {
            fn(0, 1, ctx);
            return;
        }
        if (nt > 256) nt = 256;
        pthread_t tids[255];
        hapla_ptask_t tasks[256];
        int spawned = 0;
        for (int t = 1; t < nt; t++) {
            tasks[t].fn = fn;
            tasks[t].ctx = ctx;
            tasks[t].tid = t;
            tasks[t].nt = nt;
            if (pthread_create(&tids[spawned], NULL, hapla_pthread_trampoline, &tasks[t]) != 0) {
                break;
            }
            spawned++;
        }
        fn(0, nt, ctx);
        for (int t = spawned + 1; t < nt; t++) {
            fn(t, nt, ctx);
        }
        for (int i = 0; i < spawned; i++) {
            pthread_join(tids[i], NULL);
        }
    }

    static inline int hapla_hts_is_vcf(htsFile *fp) {
        const htsFormat *fmt = hts_get_format(fp);
        return fmt != NULL && fmt->format == vcf;
    }

    static inline int hapla_hts_read_line(htsFile *fp, kstring_t *line) {
        int ret;
        do {
            ret = hts_getline(fp, '\n', line);
        } while (ret == 0);
        if (ret > 0 && line->s != NULL && memchr(line->s, '\0', line->l) != NULL) {
            return -2;
        }
        return ret;
    }

    static inline int hapla_bcf_read_str(
        const uint8_t **io_p, const uint8_t *end, const char **out_s, size_t *out_len
    ) {
        const uint8_t *p = *io_p;
        if (p >= end) return 0;
        uint8_t hdr = *p++;
        if ((hdr & 0x0Fu) != (uint8_t)BCF_BT_CHAR) return 0;
        size_t len = (size_t)(hdr >> 4);
        if (len == 15u) {
            if (p >= end) return 0;
            uint8_t th = *p;
            if ((th >> 4) != 1u) return 0;
            uint8_t t = th & 0x0Fu;
            size_t klen = (t == BCF_BT_INT8) ? 2u : ((t == BCF_BT_INT16) ? 3u : ((t == BCF_BT_INT32) ? 5u : 0u));
            if (klen == 0u || (size_t)(end - p) < klen) return 0;
            uint8_t *q = (uint8_t *)p;
            int64_t n = bcf_dec_typed_int1(p, &q);
            if (q != p + klen || n < 0) return 0;
            len = (size_t)n;
            p = q;
        }
        if ((size_t)(end - p) < len) return 0;
        *out_s = (const char *)p;
        *out_len = len;
        *io_p = p + len;
        return 1;
    }

    static inline int hapla_bcf_ref_alt(
        const bcf1_t *rec, const char **out_a0, size_t *out_l0, const char **out_a1, size_t *out_l1
    ) {
        if (rec->n_allele != 2 || rec->shared.s == NULL || rec->d.shared_dirty) return 0;
        const uint8_t *p = (const uint8_t *)rec->shared.s;
        const uint8_t *end = p + rec->shared.l;
        const char *id_s, *a0, *a1;
        size_t id_l, l0, l1;
        if (!hapla_bcf_read_str(&p, end, &id_s, &id_l)) return 0;
        if (!hapla_bcf_read_str(&p, end, &a0, &l0) || l0 == 0u) return 0;
        if (!hapla_bcf_read_str(&p, end, &a1, &l1) || l1 == 0u) return 0;
        if ((l0 == 1u ? a0[0] == '\0' : memchr(a0, '\0', l0) != NULL)
            || (l1 == 1u ? a1[0] == '\0' : memchr(a1, '\0', l1) != NULL)) {
            return 0;
        }
        *out_a0 = a0;
        *out_l0 = l0;
        *out_a1 = a1;
        *out_l1 = l1;
        return 1;
    }

    static inline int hapla_bcf_first_gt8(
        const bcf1_t *rec, int gid, Py_ssize_t N, const int8_t **out_raw
    ) {
        if (rec->n_fmt < 1 || rec->indiv.s == NULL || rec->d.indiv_dirty) return 0;
        size_t need_gt = (size_t)(2 * N);
        if (rec->indiv.l < need_gt + 3u) return 0;
        const uint8_t *p = (const uint8_t *)rec->indiv.s;
        const uint8_t *end = p + rec->indiv.l;
        uint8_t hdr0 = p[0];
        if ((hdr0 >> 4) != 1u) return 0;
        uint8_t t = hdr0 & 0x0Fu;
        size_t key_len = (t == BCF_BT_INT8) ? 2u : ((t == BCF_BT_INT16) ? 3u : ((t == BCF_BT_INT32) ? 5u : 0u));
        if (key_len == 0u || (size_t)(end - p) < key_len + 1u + need_gt) return 0;
        uint8_t *q = (uint8_t *)p;
        int64_t fid = bcf_dec_typed_int1(p, &q);
        if (q != p + key_len || fid != (int64_t)gid) return 0;
        if (*q != (uint8_t)((2u << 4) | (uint8_t)BCF_BT_INT8)) return 0;
        q++;
        if ((size_t)(end - q) < need_gt) return 0;
        *out_raw = (const int8_t *)q;
        return 1;
    }

    #if HAPLA_AVX2
    HAPLA_TARGET_AVX2
    static int hapla_decode8_avx2(
        const int8_t *__restrict raw,
        uint8_t *__restrict output,
        int samples,
        uint8_t *__restrict missing
    ) {
        int i = 0;
        uint8_t invalid = 0, absent = 0;
        __m256i zero = _mm256_setzero_si256();
        __m256i v1 = _mm256_set1_epi8(1);
        __m256i v2 = _mm256_set1_epi8(2);
        __m256i v5 = _mm256_set1_epi8(5);
        __m256i v7f = _mm256_set1_epi8(0x7F);
        __m256i v_lo_ff = _mm256_set1_epi16(0x00FF);
        __m256i v_lo_01 = _mm256_set1_epi16(0x0001);
        __m256i vinv = zero, vabs = zero;
        for (; i + 16 <= samples; i += 16) {
            __m256i v = _mm256_loadu_si256((const __m256i *)(raw + 2 * i));
            __m256i gt5 = _mm256_subs_epu8(v, v5);
            __m256i lt2 = _mm256_subs_epu8(v2, v);
            __m256i h = _mm256_and_si256(_mm256_srli_epi16(v, 1), v7f);
            _mm256_storeu_si256((__m256i *)(output + 2 * i), _mm256_sub_epi8(h, v1));
            __m256i diff = _mm256_and_si256(_mm256_xor_si256(h, _mm256_srli_epi16(h, 8)), v_lo_ff);
            __m256i unph = _mm256_cmpeq_epi16(_mm256_and_si256(_mm256_srli_epi16(v, 8), v_lo_01), zero);
            vinv = _mm256_or_si256(vinv, _mm256_or_si256(gt5, _mm256_and_si256(diff, unph)));
            vabs = _mm256_or_si256(vabs, lt2);
        }
        if (_mm256_movemask_epi8(_mm256_cmpeq_epi8(vinv, zero)) != -1) invalid = 1;
        if (_mm256_movemask_epi8(_mm256_cmpeq_epi8(vabs, zero)) != -1) absent = 1;
        for (; i < samples; i++) {
            uint8_t a = (uint8_t)raw[2 * i];
            uint8_t b = (uint8_t)raw[2 * i + 1];
            uint8_t aa = a >> 1;
            uint8_t bb = b >> 1;
            invalid |= (uint8_t)((a > 5u) | (b > 5u) | ((aa != bb) & ((b & 1u) == 0u)));
            absent |= (uint8_t)((a < 2u) | (b < 2u));
            output[2 * i] = (uint8_t)(aa - 1u);
            output[2 * i + 1] = (uint8_t)(bb - 1u);
        }
        *missing = absent != 0;
        return invalid == 0;
    }
    #endif

    static inline int hapla_decode8(
        const int8_t *__restrict raw,
        uint8_t *__restrict output,
        int samples,
        uint8_t *__restrict missing,
        int use_avx2
    ) {
        #if HAPLA_AVX2
        if (use_avx2 && samples >= 16) return hapla_decode8_avx2(raw, output, samples, missing);
        #else
        (void)use_avx2;
        #endif
        int i = 0;
        uint8_t invalid = 0, absent = 0;
        #if HAPLA_SSE2
        __m128i zero = _mm_setzero_si128();
        __m128i v1 = _mm_set1_epi8(1);
        __m128i v2 = _mm_set1_epi8(2);
        __m128i v5 = _mm_set1_epi8(5);
        __m128i v7f = _mm_set1_epi8(0x7F);
        __m128i v_lo_ff = _mm_set1_epi16(0x00FF);
        __m128i v_lo_01 = _mm_set1_epi16(0x0001);
        __m128i vinv = zero, vabs = zero;
        for (; i + 8 <= samples; i += 8) {
            __m128i v = _mm_loadu_si128((const __m128i *)(raw + 2 * i));
            __m128i gt5 = _mm_subs_epu8(v, v5);
            __m128i lt2 = _mm_subs_epu8(v2, v);
            __m128i h = _mm_and_si128(_mm_srli_epi16(v, 1), v7f);
            _mm_storeu_si128((__m128i *)(output + 2 * i), _mm_sub_epi8(h, v1));
            __m128i diff = _mm_and_si128(_mm_xor_si128(h, _mm_srli_epi16(h, 8)), v_lo_ff);
            __m128i unph = _mm_cmpeq_epi16(_mm_and_si128(_mm_srli_epi16(v, 8), v_lo_01), zero);
            vinv = _mm_or_si128(vinv, _mm_or_si128(gt5, _mm_and_si128(diff, unph)));
            vabs = _mm_or_si128(vabs, lt2);
        }
        if (_mm_movemask_epi8(_mm_cmpeq_epi8(vinv, zero)) != 0xFFFF) invalid = 1;
        if (_mm_movemask_epi8(_mm_cmpeq_epi8(vabs, zero)) != 0xFFFF) absent = 1;
        #elif HAPLA_NEON
        uint8x16_t v1 = vdupq_n_u8(1), v2 = vdupq_n_u8(2), v5 = vdupq_n_u8(5);
        uint8x16_t vinv = vdupq_n_u8(0), vabs = vdupq_n_u8(0);
        uint16x8_t v_lo_ff = vdupq_n_u16(0x00FF), v_lo_01 = vdupq_n_u16(0x0001);
        for (; i + 8 <= samples; i += 8) {
            uint8x16_t v = vld1q_u8((const uint8_t *)(raw + 2 * i));
            uint8x16_t gt5 = vcgtq_u8(v, v5);
            uint8x16_t lt2 = vcltq_u8(v, v2);
            uint8x16_t h = vshrq_n_u8(v, 1);
            vst1q_u8(output + 2 * i, vsubq_u8(h, v1));
            uint16x8_t h16 = vreinterpretq_u16_u8(h);
            uint16x8_t v16 = vreinterpretq_u16_u8(v);
            uint16x8_t diff = vandq_u16(veorq_u16(h16, vshrq_n_u16(h16, 8)), v_lo_ff);
            uint16x8_t unph = vceqzq_u16(vandq_u16(vshrq_n_u16(v16, 8), v_lo_01));
            vinv = vorrq_u8(vinv, vorrq_u8(gt5, vreinterpretq_u8_u16(vandq_u16(diff, unph))));
            vabs = vorrq_u8(vabs, lt2);
        }
        if (vmaxvq_u8(vinv) != 0) invalid = 1;
        if (vmaxvq_u8(vabs) != 0) absent = 1;
        #endif
        for (; i < samples; i++) {
            uint8_t a = (uint8_t)raw[2 * i];
            uint8_t b = (uint8_t)raw[2 * i + 1];
            uint8_t aa = a >> 1;
            uint8_t bb = b >> 1;
            invalid |= (uint8_t)((a > 5u) | (b > 5u) | ((aa != bb) & ((b & 1u) == 0u)));
            absent |= (uint8_t)((a < 2u) | (b < 2u));
            output[2 * i] = (uint8_t)(aa - 1u);
            output[2 * i + 1] = (uint8_t)(bb - 1u);
        }
        *missing = absent != 0;
        return invalid == 0;
    }

    #if HAPLA_AVX2
    HAPLA_TARGET_AVX2
    static int hapla_validate_gt8_avx2(const int8_t *__restrict raw, Py_ssize_t samples) {
        Py_ssize_t i = 0;
        uint8_t invalid = 0;
        __m256i zero = _mm256_setzero_si256();
        __m256i v5 = _mm256_set1_epi8(5);
        __m256i v7f = _mm256_set1_epi8(0x7F);
        __m256i v_lo_ff = _mm256_set1_epi16(0x00FF);
        __m256i v_lo_01 = _mm256_set1_epi16(0x0001);
        __m256i vinv = zero;
        for (; i + 16 <= samples; i += 16) {
            __m256i v = _mm256_loadu_si256((const __m256i *)(raw + 2 * i));
            __m256i gt5 = _mm256_subs_epu8(v, v5);
            __m256i h = _mm256_and_si256(_mm256_srli_epi16(v, 1), v7f);
            __m256i diff = _mm256_and_si256(_mm256_xor_si256(h, _mm256_srli_epi16(h, 8)), v_lo_ff);
            __m256i unph = _mm256_cmpeq_epi16(_mm256_and_si256(_mm256_srli_epi16(v, 8), v_lo_01), zero);
            vinv = _mm256_or_si256(vinv, _mm256_or_si256(gt5, _mm256_and_si256(diff, unph)));
        }
        if (_mm256_movemask_epi8(_mm256_cmpeq_epi8(vinv, zero)) != -1) invalid = 1;
        for (; i < samples; i++) {
            uint8_t a = (uint8_t)raw[2 * i];
            uint8_t b = (uint8_t)raw[2 * i + 1];
            uint8_t aa = a >> 1;
            uint8_t bb = b >> 1;
            invalid |= (uint8_t)((a > 5u) | (b > 5u) | ((aa != bb) & ((b & 1u) == 0u)));
        }
        return invalid == 0;
    }
    #endif

    static inline int hapla_validate_gt8(
        const int8_t *__restrict raw, Py_ssize_t samples, int use_avx2
    ) {
        #if HAPLA_AVX2
        if (use_avx2 && samples >= 16) return hapla_validate_gt8_avx2(raw, samples);
        #else
        (void)use_avx2;
        #endif
        Py_ssize_t i = 0;
        uint8_t invalid = 0;
        #if HAPLA_SSE2
        __m128i zero = _mm_setzero_si128();
        __m128i v5 = _mm_set1_epi8(5);
        __m128i v7f = _mm_set1_epi8(0x7F);
        __m128i v_lo_ff = _mm_set1_epi16(0x00FF);
        __m128i v_lo_01 = _mm_set1_epi16(0x0001);
        __m128i vinv = zero;
        for (; i + 8 <= samples; i += 8) {
            __m128i v = _mm_loadu_si128((const __m128i *)(raw + 2 * i));
            __m128i gt5 = _mm_subs_epu8(v, v5);
            __m128i h = _mm_and_si128(_mm_srli_epi16(v, 1), v7f);
            __m128i diff = _mm_and_si128(_mm_xor_si128(h, _mm_srli_epi16(h, 8)), v_lo_ff);
            __m128i unph = _mm_cmpeq_epi16(_mm_and_si128(_mm_srli_epi16(v, 8), v_lo_01), zero);
            vinv = _mm_or_si128(vinv, _mm_or_si128(gt5, _mm_and_si128(diff, unph)));
        }
        if (_mm_movemask_epi8(_mm_cmpeq_epi8(vinv, zero)) != 0xFFFF) invalid = 1;
        #elif HAPLA_NEON
        uint8x16_t v5 = vdupq_n_u8(5), vinv = vdupq_n_u8(0);
        uint16x8_t v_lo_ff = vdupq_n_u16(0x00FF), v_lo_01 = vdupq_n_u16(0x0001);
        for (; i + 8 <= samples; i += 8) {
            uint8x16_t v = vld1q_u8((const uint8_t *)(raw + 2 * i));
            uint8x16_t gt5 = vcgtq_u8(v, v5);
            uint16x8_t h16 = vreinterpretq_u16_u8(vshrq_n_u8(v, 1));
            uint16x8_t v16 = vreinterpretq_u16_u8(v);
            uint16x8_t diff = vandq_u16(veorq_u16(h16, vshrq_n_u16(h16, 8)), v_lo_ff);
            uint16x8_t unph = vceqzq_u16(vandq_u16(vshrq_n_u16(v16, 8), v_lo_01));
            vinv = vorrq_u8(vinv, vorrq_u8(gt5, vreinterpretq_u8_u16(vandq_u16(diff, unph))));
        }
        if (vmaxvq_u8(vinv) != 0) invalid = 1;
        #endif
        for (; i < samples; i++) {
            uint8_t a = (uint8_t)raw[2 * i];
            uint8_t b = (uint8_t)raw[2 * i + 1];
            uint8_t aa = a >> 1;
            uint8_t bb = b >> 1;
            invalid |= (uint8_t)((a > 5u) | (b > 5u) | ((aa != bb) & ((b & 1u) == 0u)));
        }
        return invalid == 0;
    }

    static inline int hapla_bcf_init_gt8(
        kstring_t *ks, int dst_gid, Py_ssize_t out_n, int8_t **out_gt8
    ) {
        ks->l = 0;
        ks->m = 0;
        ks->s = NULL;
        if (bcf_enc_int1(ks, dst_gid) < 0) return -1;
        if (bcf_enc_size(ks, 2, BCF_BT_INT8) < 0) return -1;
        size_t hdr_len = ks->l;
        size_t total = hdr_len + (size_t)(2 * out_n);
        if (ks_resize(ks, total) < 0) return -1;
        ks->l = total;
        *out_gt8 = (int8_t *)(ks->s + hdr_len);
        return 0;
    }

    static inline int hapla_bcf_write_gt8(
        htsFile *dst,
        bcf_hdr_t *dst_hdr,
        bcf1_t *rec,
        const kstring_t *gt_ks,
        uint32_t out_n
    ) {
        kstring_t saved_indiv = rec->indiv;
        uint32_t saved_n_fmt = rec->n_fmt;
        uint32_t saved_n_sample = rec->n_sample;
        int saved_unpacked = rec->unpacked;
        int saved_dirty = rec->d.indiv_dirty;
        rec->indiv = *gt_ks;
        rec->n_fmt = 1;
        rec->n_sample = out_n;
        rec->unpacked &= ~BCF_UN_FMT;
        rec->d.indiv_dirty = 0;
        int rc = bcf_write(dst, dst_hdr, rec);
        rec->indiv = saved_indiv;
        rec->n_fmt = saved_n_fmt;
        rec->n_sample = saved_n_sample;
        rec->unpacked = saved_unpacked;
        rec->d.indiv_dirty = saved_dirty;
        return rc;
    }

    static inline int hapla_txt_is_delim(char ch) {
        return ch == ' ' || ch == '\t' || ch == '\v' || ch == '\f'
            || ch == '\n' || ch == '\r' || ch == '#';
    }

    static inline int hapla_txt_is_hspace(char ch) {
        return ch == ' ' || ch == '\t' || ch == '\v' || ch == '\f';
    }

    typedef struct {
        size_t *beg;
        size_t *end;
        Py_ssize_t len;
        Py_ssize_t cap;
    } hapla_lines_t;

    static inline int hapla_lines_push(hapla_lines_t *ls, size_t b, size_t e) {
        if (ls->len == ls->cap) {
            Py_ssize_t ncap = ls->cap ? ls->cap * 2 : 1024;
            size_t *nb = (size_t *)realloc(ls->beg, (size_t)ncap * sizeof(size_t));
            if (!nb) return -1;
            ls->beg = nb;
            size_t *ne = (size_t *)realloc(ls->end, (size_t)ncap * sizeof(size_t));
            if (!ne) return -1;
            ls->end = ne;
            ls->cap = ncap;
        }
        ls->beg[ls->len] = b;
        ls->end[ls->len] = e;
        ls->len++;
        return 0;
    }

    static inline int hapla_split_chunk_lines(
        const char *buf, size_t work_end, hapla_lines_t *ls
    ) {
        ls->len = 0;
        size_t pos = 0;
        while (pos < work_end) {
            const char *nl = (const char *)memchr(buf + pos, '\n', work_end - pos);
            size_t le = nl ? (size_t)(nl - buf) : work_end;
            size_t nxt = nl ? (le + 1) : work_end;
            if (le > pos && buf[le - 1] == '\r') le--;
            while (pos < le && hapla_txt_is_hspace(buf[pos])) pos++;
            if (pos < le && buf[pos] != '#') {
                if (hapla_lines_push(ls, pos, le) != 0) return -1;
            }
            pos = nxt;
        }
        return 0;
    }

    static inline const char *hapla_try_mmap_file(FILE *fp, size_t *out_size) {
        struct stat st;
        int fd = fileno(fp);
        if (fd < 0 || fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) return NULL;
        if (st.st_size < (off_t)(256 * 1024)) return NULL;
        if ((uint64_t)st.st_size > (uint64_t)SIZE_MAX) return NULL;
        size_t sz = (size_t)st.st_size;
        void *p = mmap(NULL, sz, PROT_READ, MAP_PRIVATE, fd, 0);
        if (p == MAP_FAILED) return NULL;
        *out_size = sz;
        return (const char *)p;
    }

    static inline Py_ssize_t hapla_count_data_lines(const char *buf, size_t beg, size_t end) {
        Py_ssize_t cnt = 0;
        size_t pos = beg;
        while (pos < end) {
            const char *nl = (const char *)memchr(buf + pos, '\n', end - pos);
            size_t le = nl ? (size_t)(nl - buf) : end;
            size_t nxt = nl ? (le + 1) : end;
            if (le > pos && buf[le - 1] == '\r') le--;
            while (pos < le && hapla_txt_is_hspace(buf[pos])) pos++;
            if (pos < le && buf[pos] != '#') cnt++;
            pos = nxt;
        }
        return cnt;
    }

    typedef struct {
        const char *base;
        const size_t *sbeg;
        const size_t *send;
        Py_ssize_t *srows;
    } hapla_count_ctx_t;

    static void hapla_count_worker(int tid, int nt, void *arg) {
        (void)nt;
        hapla_count_ctx_t *c = (hapla_count_ctx_t *)arg;
        c->srows[tid] = hapla_count_data_lines(c->base, c->sbeg[tid], c->send[tid]);
    }

    static inline int hapla_partition_mmap(
        const char *base,
        size_t fsize,
        int nt,
        int use_omp,
        size_t *sbeg,
        size_t *send,
        Py_ssize_t *srows,
        Py_ssize_t *srow0,
        Py_ssize_t *out_total
    ) {
        int ns = hapla_clamp_threads(nt, use_omp);
        sbeg[0] = 0;
        for (int t = 1; t < ns; t++) {
            size_t cut = (size_t)(((uint64_t)fsize * (uint64_t)t) / (uint64_t)ns);
            if (cut <= sbeg[t - 1]) {
                sbeg[t] = sbeg[t - 1];
            } else {
                const char *nl = (const char *)memchr(base + (cut - 1), '\n', fsize - (cut - 1));
                sbeg[t] = nl ? (size_t)(nl - base) + 1 : fsize;
            }
            send[t - 1] = sbeg[t];
        }
        send[ns - 1] = fsize;
        if (use_omp) {
            #pragma omp parallel for schedule(static) num_threads(ns)
            for (int t = 0; t < ns; t++) {
                srows[t] = hapla_count_data_lines(base, sbeg[t], send[t]);
            }
        } else {
            hapla_count_ctx_t ctx = { base, sbeg, send, srows };
            hapla_pfor(ns, hapla_count_worker, &ctx);
        }
        Py_ssize_t total = 0;
        for (int t = 0; t < ns; t++) {
            srow0[t] = total;
            total += srows[t];
        }
        *out_total = total;
        return ns;
    }

    static inline int hapla_finish_text_line(
        const char *p, const char *end, const char **out_next
    ) {
        while (p < end && hapla_txt_is_hspace(*p)) p++;
        if (p < end && *p == '#') {
            const char *nl = (const char *)memchr(p, '\n', (size_t)(end - p));
            p = nl ? (nl + 1) : end;
            if (out_next) *out_next = p;
            return 0;
        }
        if (p < end && *p == '\r') p++;
        if (p < end && *p != '\n') return 2;
        if (p < end && *p == '\n') p++;
        if (out_next) *out_next = p;
        return 0;
    }

    static inline int hapla_parse_path_tail(
        const char **io_p,
        const char *end,
        int16_t *__restrict dst,
        Py_ssize_t *io_col,
        Py_ssize_t W,
        int K
    ) {
        const char *p = *io_p;
        Py_ssize_t col = *io_col;
        if (col > 0) {
            while (p < end && hapla_txt_is_hspace(*p)) p++;
        }
        if (p >= end || *p == '#' || *p == '\n' || *p == '\r') return 2;
        int neg = 0;
        if (*p == '-') { neg = 1; p++; }
        else if (*p == '+') { p++; }
        if (p >= end) return 3;
        unsigned char d = (unsigned char)*p;
        if (d < '0' || d > '9') return 3;
        int64_t val = 0;
        while (p < end) {
            d = (unsigned char)*p;
            if (d < '0' || d > '9') break;
            if (val < 1000000000LL) val = val * 10 + (d - '0');
            p++;
        }
        if (p < end && !hapla_txt_is_delim(*p)) return 3;
        if (neg) val = -val;
        if (val < -1 || val >= K) return 3;
        dst[col++] = (int16_t)val;
        if (col < W && p < end && *p == ' ') p++;
        *io_p = p;
        *io_col = col;
        return 0;
    }

    #if HAPLA_AVX2
    HAPLA_TARGET_AVX2
    static int hapla_parse_path_line_avx2(
        const char *__restrict s,
        const char *__restrict end,
        int16_t *__restrict dst,
        Py_ssize_t W,
        int K,
        const char **out_next
    ) {
        const char *p = s;
        Py_ssize_t col = 0;
        int k_fast = (K < 10) ? K : 10;
        __m256i v_zero = _mm256_setzero_si256();
        __m256i v_0 = _mm256_set1_epi16('0');
        __m256i v_kf = _mm256_set1_epi16((short)k_fast);
        __m256i v_sp = _mm256_set1_epi16(' ');
        __m256i v_ff = _mm256_set1_epi16(0x00FF);

        while (col < W) {
            while (col + 16 <= W && (size_t)(end - p) >= 32) {
                __m256i v = _mm256_loadu_si256((const __m256i *)p);
                __m256i hi = _mm256_srli_epi16(v, 8);
                __m256i lo = _mm256_and_si256(v, v_ff);
                __m256i sp_ok = _mm256_cmpeq_epi16(hi, v_sp);
                __m256i dig = _mm256_sub_epi16(lo, v_0);
                __m256i dig_ok = _mm256_andnot_si256(
                    _mm256_cmpgt_epi16(v_zero, dig), _mm256_cmpgt_epi16(v_kf, dig)
                );
                if (_mm256_movemask_epi8(_mm256_and_si256(sp_ok, dig_ok)) != -1) break;
                _mm256_storeu_si256((__m256i *)(dst + col), dig);
                col += 16;
                p += 32;
            }
            if (col >= W) break;
            if ((size_t)(end - p) > 3) {
                unsigned char c0 = (unsigned char)p[0];
                unsigned char c1 = (unsigned char)p[1];
                if ((unsigned char)(c0 - '0') < (unsigned char)k_fast && c1 == ' ') {
                    dst[col++] = (int16_t)(c0 - '0');
                    p += 2;
                    continue;
                } else if (c0 == '-' && c1 == '1' && p[2] == ' ') {
                    dst[col++] = -1;
                    p += 3;
                    continue;
                } else if (K > 10 && (unsigned char)(c0 - '1') <= 8u
                           && (unsigned char)(c1 - '0') <= 9u && p[2] == ' ') {
                    int v = (c0 - '0') * 10 + (c1 - '0');
                    if (v < K) {
                        dst[col++] = (int16_t)v;
                        p += 3;
                        continue;
                    }
                }
            }
            int st = hapla_parse_path_tail(&p, end, dst, &col, W, K);
            if (st) return st;
        }
        return hapla_finish_text_line(p, end, out_next);
    }
    #endif

    static int hapla_parse_path_line(
        const char *__restrict s,
        const char *__restrict end,
        int16_t *__restrict dst,
        Py_ssize_t W,
        int K,
        int use_avx2,
        const char **out_next
    ) {
        #if HAPLA_AVX2
        if (use_avx2 && W >= 16) {
            return hapla_parse_path_line_avx2(s, end, dst, W, K, out_next);
        }
        #else
        (void)use_avx2;
        #endif
        const char *p = s;
        Py_ssize_t col = 0;
        int k_fast = (K < 10) ? K : 10;
        #if HAPLA_NEON
        uint8x16_t v_0 = vdupq_n_u8('0');
        uint8x16_t v_kf = vdupq_n_u8((uint8_t)k_fast);
        uint8x16_t v_sp = vdupq_n_u8(' ');
        #elif HAPLA_SSE2
        __m128i v_zero = _mm_setzero_si128();
        __m128i v_0 = _mm_set1_epi16('0');
        __m128i v_kf = _mm_set1_epi16((short)k_fast);
        __m128i v_sp = _mm_set1_epi16(' ');
        __m128i v_ff = _mm_set1_epi16(0x00FF);
        #endif

        while (col < W) {
            #if HAPLA_NEON
            while (col + 16 <= W && (size_t)(end - p) >= 32) {
                uint8x16x2_t d = vld2q_u8((const uint8_t *)p);
                uint8x16_t dig = vsubq_u8(d.val[0], v_0);
                uint8x16_t ok = vandq_u8(vceqq_u8(d.val[1], v_sp), vcltq_u8(dig, v_kf));
                if (vminvq_u8(ok) != 0xFFu) break;
                vst1q_s16(dst + col, vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(dig))));
                vst1q_s16(dst + col + 8, vreinterpretq_s16_u16(vmovl_high_u8(dig)));
                col += 16;
                p += 32;
            }
            if (col >= W) break;
            if ((size_t)(end - p) > 3) {
                unsigned char c0 = (unsigned char)p[0];
                unsigned char c1 = (unsigned char)p[1];
                if ((unsigned char)(c0 - '0') < (unsigned char)k_fast && c1 == ' ') {
                    dst[col++] = (int16_t)(c0 - '0');
                    p += 2;
                    continue;
                } else if (c0 == '-' && c1 == '1' && p[2] == ' ') {
                    dst[col++] = -1;
                    p += 3;
                    continue;
                } else if (K > 10 && (unsigned char)(c0 - '1') <= 8u
                           && (unsigned char)(c1 - '0') <= 9u && p[2] == ' ') {
                    int v = (c0 - '0') * 10 + (c1 - '0');
                    if (v < K) {
                        dst[col++] = (int16_t)v;
                        p += 3;
                        continue;
                    }
                }
            }
            #elif HAPLA_SSE2
            while (col + 8 <= W && (size_t)(end - p) >= 16) {
                __m128i v = _mm_loadu_si128((const __m128i *)p);
                __m128i hi = _mm_srli_epi16(v, 8);
                __m128i lo = _mm_and_si128(v, v_ff);
                __m128i sp_ok = _mm_cmpeq_epi16(hi, v_sp);
                __m128i dig = _mm_sub_epi16(lo, v_0);
                __m128i dig_ok = _mm_andnot_si128(
                    _mm_cmpgt_epi16(v_zero, dig), _mm_cmpgt_epi16(v_kf, dig)
                );
                if (_mm_movemask_epi8(_mm_and_si128(sp_ok, dig_ok)) != 0xFFFF) break;
                _mm_storeu_si128((__m128i *)(dst + col), dig);
                col += 8;
                p += 16;
            }
            if (col >= W) break;
            if ((size_t)(end - p) > 3) {
                unsigned char c0 = (unsigned char)p[0];
                unsigned char c1 = (unsigned char)p[1];
                if ((unsigned char)(c0 - '0') < (unsigned char)k_fast && c1 == ' ') {
                    dst[col++] = (int16_t)(c0 - '0');
                    p += 2;
                    continue;
                } else if (c0 == '-' && c1 == '1' && p[2] == ' ') {
                    dst[col++] = -1;
                    p += 3;
                    continue;
                } else if (K > 10 && (unsigned char)(c0 - '1') <= 8u
                           && (unsigned char)(c1 - '0') <= 9u && p[2] == ' ') {
                    int v = (c0 - '0') * 10 + (c1 - '0');
                    if (v < K) {
                        dst[col++] = (int16_t)v;
                        p += 3;
                        continue;
                    }
                }
            }
            #else
            while (col < W && (size_t)(end - p) > 3) {
                unsigned char c0 = (unsigned char)p[0];
                unsigned char c1 = (unsigned char)p[1];
                if ((unsigned char)(c0 - '0') < (unsigned char)k_fast && c1 == ' ') {
                    dst[col++] = (int16_t)(c0 - '0');
                    p += 2;
                } else if (c0 == '-' && c1 == '1' && p[2] == ' ') {
                    dst[col++] = -1;
                    p += 3;
                } else if (K > 10 && (unsigned char)(c0 - '1') <= 8u
                           && (unsigned char)(c1 - '0') <= 9u && p[2] == ' ') {
                    int v = (c0 - '0') * 10 + (c1 - '0');
                    if (v < K) {
                        dst[col++] = (int16_t)v;
                        p += 3;
                    } else {
                        break;
                    }
                } else {
                    break;
                }
            }
            if (col >= W) break;
            #endif
            int st = hapla_parse_path_tail(&p, end, dst, &col, W, K);
            if (st) return st;
        }
        return hapla_finish_text_line(p, end, out_next);
    }

    static inline int hapla_scan_path_span(
        const char *buf,
        size_t pos,
        size_t end,
        int16_t *__restrict out,
        Py_ssize_t r0,
        Py_ssize_t H,
        Py_ssize_t W,
        int K,
        int use_avx2,
        Py_ssize_t *out_r,
        Py_ssize_t *out_err_row
    ) {
        Py_ssize_t r = r0;
        const char *endp = buf + end;
        while (pos < end) {
            while (pos < end && hapla_txt_is_hspace(buf[pos])) pos++;
            if (pos >= end) break;
            char ch = buf[pos];
            if (ch == '\n') {
                pos++;
                continue;
            }
            if (ch == '\r' && (pos + 1 == end || buf[pos + 1] == '\n')) {
                pos += (pos + 1 < end) ? 2 : 1;
                continue;
            }
            if (ch == '#') {
                const char *nl = (const char *)memchr(buf + pos, '\n', end - pos);
                pos = nl ? (size_t)(nl - buf) + 1 : end;
                continue;
            }
            if (r >= H) {
                if (out_r) *out_r = r;
                if (out_err_row) *out_err_row = r;
                return 2;
            }
            const char *nxt = NULL;
            int st = hapla_parse_path_line(buf + pos, endp, out + r * W, W, K, use_avx2, &nxt);
            if (st) {
                if (out_r) *out_r = r;
                if (out_err_row) *out_err_row = r;
                return st;
            }
            r++;
            pos = (size_t)(nxt - buf);
        }
        if (out_r) *out_r = r;
        return 0;
    }

    typedef struct {
        const char *mapped;
        const size_t *sbeg;
        const size_t *send;
        const Py_ssize_t *srow0;
        int16_t *out;
        Py_ssize_t H;
        Py_ssize_t W;
        int K;
        int use_avx2;
        int *err_st;
        Py_ssize_t *err_row;
    } hapla_path_mmap_ctx_t;

    static void hapla_path_mmap_worker(int tid, int nt, void *arg) {
        (void)nt;
        hapla_path_mmap_ctx_t *c = (hapla_path_mmap_ctx_t *)arg;
        Py_ssize_t r0 = c->srow0[tid];
        c->err_st[tid] = 0;
        c->err_row[tid] = c->H;
        if (r0 >= c->H) return;
        Py_ssize_t er = c->H;
        int st = hapla_scan_path_span(
            c->mapped, c->sbeg[tid], c->send[tid], c->out, r0, c->H, c->W, c->K, c->use_avx2,
            NULL, &er
        );
        if (st) {
            c->err_st[tid] = st;
            c->err_row[tid] = er;
        }
    }

    typedef struct {
        const char *buf;
        const size_t *beg;
        const size_t *end;
        int16_t *out;
        Py_ssize_t row;
        Py_ssize_t parse_n;
        Py_ssize_t W;
        int K;
        int use_avx2;
        int *err_st;
        Py_ssize_t *err_k;
    } hapla_path_chunk_ctx_t;

    static void hapla_path_chunk_worker(int tid, int nt, void *arg) {
        hapla_path_chunk_ctx_t *c = (hapla_path_chunk_ctx_t *)arg;
        Py_ssize_t k0 = (c->parse_n * tid) / nt;
        Py_ssize_t k1 = (c->parse_n * (tid + 1)) / nt;
        c->err_st[tid] = 0;
        c->err_k[tid] = c->parse_n;
        for (Py_ssize_t k = k0; k < k1; k++) {
            int st = hapla_parse_path_line(
                c->buf + c->beg[k], c->buf + c->end[k],
                c->out + (c->row + k) * c->W, c->W, c->K, c->use_avx2, NULL
            );
            if (st) {
                c->err_st[tid] = st;
                c->err_k[tid] = k;
                break;
            }
        }
    }

    // Returns: 0 OK, 1 IO error, 2 dimension mismatch, 3 invalid label, 4 OOM
    static int hapla_read_path_file(
        const char *path,
        int16_t *__restrict out,
        Py_ssize_t H,
        Py_ssize_t W,
        int K,
        int threads,
        int use_omp
    ) {
        FILE *fp = fopen(path, "rb");
        if (!fp) return 1;
        int nt = hapla_clamp_threads(threads, use_omp);
        if ((Py_ssize_t)nt > H) nt = (int)H;
        if (nt < 1) nt = 1;
        int use_avx2 = hapla_has_avx2();
        size_t fsize = 0;
        const char *mapped = hapla_try_mmap_file(fp, &fsize);
        if (mapped) {
            int status = 0;
            if (nt > 1 && H >= 16) {
                size_t sbeg[256], send[256];
                Py_ssize_t srows[256], srow0[256], total_rows = 0;
                int ns = hapla_partition_mmap(
                    mapped, fsize, nt, use_omp, sbeg, send, srows, srow0, &total_rows
                );
                int err_st[256];
                Py_ssize_t err_row[256];
                hapla_path_mmap_ctx_t ctx = {
                    mapped, sbeg, send, srow0, out, H, W, K, use_avx2, err_st, err_row
                };
                if (use_omp) {
                    #pragma omp parallel for schedule(static) num_threads(ns)
                    for (int t = 0; t < ns; t++) {
                        hapla_path_mmap_worker(t, ns, &ctx);
                    }
                } else {
                    hapla_pfor(ns, hapla_path_mmap_worker, &ctx);
                }
                Py_ssize_t best_row = H;
                int best_st = 0;
                for (int t = 0; t < ns; t++) {
                    if (err_st[t] && err_row[t] < best_row) {
                        best_row = err_row[t];
                        best_st = err_st[t];
                    }
                }
                status = best_st ? best_st : (total_rows == H ? 0 : 2);
            } else {
                Py_ssize_t r = 0;
                status = hapla_scan_path_span(
                    mapped, 0, fsize, out, 0, H, W, K, use_avx2, &r, NULL
                );
                if (status == 0 && r != H) status = 2;
            }
            munmap((void *)mapped, fsize);
            fclose(fp);
            return status;
        }
        size_t cap = (nt > 1 && H >= 16) ? (32u * 1024u * 1024u) : (1024u * 1024u);
        char *buf = (char *)malloc(cap);
        if (!buf) { fclose(fp); return 4; }
        hapla_lines_t ls = {NULL, NULL, 0, 0};
        size_t rem = 0;
        Py_ssize_t row = 0;
        int status = 0, eof = 0;

        while (!status) {
            size_t want = cap - rem;
            size_t got = fread(buf + rem, 1, want, fp);
            size_t len = rem + got;
            if (got < want) {
                if (ferror(fp)) { status = 1; break; }
                eof = 1;
            }
            if (len == 0) break;
            size_t work_end = len;
            if (!eof) {
                size_t scan = len;
                while (scan > 0 && buf[scan - 1] != '\n') scan--;
                if (scan == 0) {
                    size_t ncap = cap * 2;
                    char *nb = (char *)realloc(buf, ncap);
                    if (!nb) { status = 4; break; }
                    buf = nb;
                    cap = ncap;
                    rem = len;
                    continue;
                }
                work_end = scan;
            }
            if (hapla_split_chunk_lines(buf, work_end, &ls) != 0) { status = 4; break; }
            if (ls.len > 0) {
                Py_ssize_t parse_n = (row + ls.len > H) ? (H - row) : ls.len;
                int do_par = (nt > 1 && parse_n >= 4 && (use_omp || parse_n * W >= 65536));
                if (do_par) {
                    int nuse = (Py_ssize_t)nt > parse_n ? (int)parse_n : nt;
                    int err_st[256];
                    Py_ssize_t err_k[256];
                    hapla_path_chunk_ctx_t ctx = {
                        buf, ls.beg, ls.end, out, row, parse_n, W, K, use_avx2, err_st, err_k
                    };
                    if (use_omp) {
                        #pragma omp parallel for schedule(static) num_threads(nuse)
                        for (int t = 0; t < nuse; t++) {
                            hapla_path_chunk_worker(t, nuse, &ctx);
                        }
                    } else {
                        hapla_pfor(nuse, hapla_path_chunk_worker, &ctx);
                    }
                    Py_ssize_t best_k = parse_n;
                    int best_st = 0;
                    for (int t = 0; t < nuse; t++) {
                        if (err_st[t] && err_k[t] < best_k) {
                            best_k = err_k[t];
                            best_st = err_st[t];
                        }
                    }
                    if (best_st) status = best_st;
                } else {
                    for (Py_ssize_t k = 0; k < parse_n; k++) {
                        status = hapla_parse_path_line(
                            buf + ls.beg[k], buf + ls.end[k],
                            out + (row + k) * W, W, K, use_avx2, NULL
                        );
                        if (status) break;
                    }
                }
                if (!status && row + ls.len > H) status = 2;
                row += ls.len;
            }
            rem = len - work_end;
            if (rem > 0) memmove(buf, buf + work_end, rem);
            if (eof) break;
        }
        if (status == 0 && row != H) status = 2;
        free(ls.beg);
        free(ls.end);
        free(buf);
        fclose(fp);
        return status;
    }

    static const double HAPLA_POW10[16] = {
        1.0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7,
        1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15
    };
    static const uint64_t HAPLA_INT_POW10[16] = {
        1ULL, 10ULL, 100ULL, 1000ULL, 10000ULL, 100000ULL,
        1000000ULL, 10000000ULL, 100000000ULL, 1000000000ULL,
        10000000000ULL, 100000000000ULL, 1000000000000ULL,
        10000000000000ULL, 100000000000000ULL, 1000000000000000ULL
    };

    static inline int hapla_check_support(
        uint64_t mant,
        int frac,
        const uint64_t *t_lo,
        const uint64_t *t_hi,
        double threshold,
        int16_t *cell
    ) {
        if (mant > HAPLA_INT_POW10[frac]) return 3;
        if (mant < t_lo[frac]) {
            *cell = -1;
        } else if (mant <= t_hi[frac]) {
            if ((double)mant / HAPLA_POW10[frac] < threshold) *cell = -1;
        }
        return 0;
    }

    static int hapla_parse_support_line(
        const char *__restrict s,
        const char *__restrict end,
        int16_t *__restrict dst,
        Py_ssize_t W,
        const uint64_t *t_lo,
        const uint64_t *t_hi,
        double threshold,
        const char **out_next
    ) {
        const char *p = s;
        Py_ssize_t col = 0;

        while (col < W) {
            // Fast path for space-separated [0, 1] decimals and exact 0/1 tokens
            while (col < W && (size_t)(end - p) > 20) {
                char c0 = p[0];
                char c1 = p[1];
                if (c0 == '0' && c1 == '.') {
                    #if HAPLA_VCF_LE
                    if (p[10] == ' ') {
                        uint64_t w8;
                        memcpy(&w8, p + 2, 8);
                        if ((w8 & 0xF0F0F0F0F0F0F0F0ULL) == 0x3030303030303030ULL) {
                            uint64_t d = w8 & 0x0F0F0F0F0F0F0F0FULL;
                            if (((d + 0x0606060606060606ULL) & 0xF0F0F0F0F0F0F0F0ULL) == 0) {
                                d = ((d * 10ULL) + (d >> 8)) & 0x00FF00FF00FF00FFULL;
                                d = ((d * 100ULL) + (d >> 16)) & 0x0000FFFF0000FFFFULL;
                                uint64_t mant = ((d * 10000ULL) + (d >> 32)) & 0x00000000FFFFFFFFULL;
                                if (mant < t_lo[8]) {
                                    dst[col] = -1;
                                } else if (mant <= t_hi[8]) {
                                    if ((double)mant / HAPLA_POW10[8] < threshold) dst[col] = -1;
                                }
                                col++;
                                p += 11;
                                continue;
                            }
                        }
                    }
                    #endif
                    uint64_t mant = 0;
                    const char *q = p + 2;
                    int frac = 0;
                    while (frac < 14) {
                        unsigned char d = (unsigned char)(q[0] - '0');
                        if (d > 9u) break;
                        mant = mant * 10ULL + (uint64_t)d;
                        frac++;
                        q++;
                    }
                    if (q[0] == ' ' && frac > 0) {
                        if (mant < t_lo[frac]) {
                            dst[col] = -1;
                        } else if (mant <= t_hi[frac]) {
                            if ((double)mant / HAPLA_POW10[frac] < threshold) dst[col] = -1;
                        }
                        col++;
                        p = q + 1;
                    } else {
                        break;
                    }
                } else if (c0 == '1' && c1 == ' ') {
                    #if HAPLA_VCF_LE
                    while (col + 4 <= W && (size_t)(end - p) > 20) {
                        uint64_t w8;
                        memcpy(&w8, p, 8);
                        if (w8 != 0x2031203120312031ULL) break;
                        col += 4;
                        p += 8;
                    }
                    if (col < W && (size_t)(end - p) > 20 && p[0] == '1' && p[1] == ' ') {
                        col++;
                        p += 2;
                    }
                    #else
                    col++;
                    p += 2;
                    #endif
                } else if (c0 == '1' && c1 == '.') {
                    uint64_t mant = 1;
                    const char *q = p + 2;
                    int frac = 0;
                    while (frac < 14) {
                        unsigned char d = (unsigned char)(q[0] - '0');
                        if (d > 9u) break;
                        mant = mant * 10ULL + (uint64_t)d;
                        frac++;
                        q++;
                    }
                    if (q[0] == ' ') {
                        int st = hapla_check_support(mant, frac, t_lo, t_hi, threshold, &dst[col]);
                        if (st) return st;
                        col++;
                        p = q + 1;
                    } else {
                        break;
                    }
                } else if (c0 == '0' && c1 == ' ') {
                    if (threshold > 0.0) dst[col] = -1;
                    col++;
                    p += 2;
                } else {
                    break;
                }
            }
            if (col >= W) break;
            if (col > 0) {
                while (p < end && hapla_txt_is_hspace(*p)) p++;
            }
            if (p >= end || *p == '#' || *p == '\n' || *p == '\r') return 2;
            int fast_ok = 0;
            if ((unsigned char)(*p - '0') <= 9u) {
                uint64_t mant = 0;
                int ndig = 0, frac = 0, seen_dot = 0;
                const char *q = p;
                while (q < end) {
                    unsigned char c = (unsigned char)*q;
                    if ((unsigned char)(c - '0') <= 9u) {
                        if (ndig < 15) {
                            mant = mant * 10ULL + (uint64_t)(c - '0');
                            ndig++;
                            if (seen_dot) frac++;
                        } else {
                            ndig = 16;
                            break;
                        }
                        q++;
                    } else if (c == '.' && !seen_dot) {
                        seen_dot = 1;
                        q++;
                    } else {
                        break;
                    }
                }
                if (ndig > 0 && ndig <= 15 && (q == end || hapla_txt_is_delim(*q))) {
                    int st = hapla_check_support(mant, frac, t_lo, t_hi, threshold, &dst[col]);
                    if (st) return st;
                    p = q;
                    fast_ok = 1;
                }
            }
            if (!fast_ok) {
                const char *tok_beg = p;
                while (p < end && !hapla_txt_is_delim(*p)) p++;
                size_t tlen = (size_t)(p - tok_beg);
                if (tlen == 0 || tlen >= 255) return 3;
                char tok[256];
                memcpy(tok, tok_beg, tlen);
                tok[tlen] = '\0';
                const char *pchk = (tok[0] == '+' || tok[0] == '-') ? tok + 1 : tok;
                if (pchk[0] == '0' && (pchk[1] == 'x' || pchk[1] == 'X')) return 3;
                char *endp = NULL;
                double val = strtod(tok, &endp);
                if (endp != tok + tlen || !isfinite(val) || val < 0.0 || val > 1.0) return 3;
                if (val < threshold) dst[col] = -1;
            }
            col++;
            if (col < W && p < end && *p == ' ') p++;
        }
        return hapla_finish_text_line(p, end, out_next);
    }

    static inline int hapla_scan_support_span(
        const char *buf,
        size_t pos,
        size_t end,
        int16_t *__restrict arr,
        Py_ssize_t r0,
        Py_ssize_t H,
        Py_ssize_t W,
        const uint64_t *t_lo,
        const uint64_t *t_hi,
        double threshold,
        Py_ssize_t *out_r,
        Py_ssize_t *out_err_row
    ) {
        Py_ssize_t r = r0;
        const char *endp = buf + end;
        while (pos < end) {
            while (pos < end && hapla_txt_is_hspace(buf[pos])) pos++;
            if (pos >= end) break;
            char ch = buf[pos];
            if (ch == '\n') {
                pos++;
                continue;
            }
            if (ch == '\r' && (pos + 1 == end || buf[pos + 1] == '\n')) {
                pos += (pos + 1 < end) ? 2 : 1;
                continue;
            }
            if (ch == '#') {
                const char *nl = (const char *)memchr(buf + pos, '\n', end - pos);
                pos = nl ? (size_t)(nl - buf) + 1 : end;
                continue;
            }
            if (r >= H) {
                if (out_r) *out_r = r;
                if (out_err_row) *out_err_row = r;
                return 2;
            }
            const char *nxt = NULL;
            int st = hapla_parse_support_line(
                buf + pos, endp, arr + r * W, W, t_lo, t_hi, threshold, &nxt
            );
            if (st) {
                if (out_r) *out_r = r;
                if (out_err_row) *out_err_row = r;
                return st;
            }
            r++;
            pos = (size_t)(nxt - buf);
        }
        if (out_r) *out_r = r;
        return 0;
    }

    typedef struct {
        const char *mapped;
        const size_t *sbeg;
        const size_t *send;
        const Py_ssize_t *srow0;
        int16_t *arr;
        Py_ssize_t H;
        Py_ssize_t W;
        const uint64_t *t_lo;
        const uint64_t *t_hi;
        double threshold;
        int *err_st;
        Py_ssize_t *err_row;
    } hapla_sup_mmap_ctx_t;

    static void hapla_sup_mmap_worker(int tid, int nt, void *arg) {
        (void)nt;
        hapla_sup_mmap_ctx_t *c = (hapla_sup_mmap_ctx_t *)arg;
        Py_ssize_t r0 = c->srow0[tid];
        c->err_st[tid] = 0;
        c->err_row[tid] = c->H;
        if (r0 >= c->H) return;
        Py_ssize_t er = c->H;
        int st = hapla_scan_support_span(
            c->mapped, c->sbeg[tid], c->send[tid], c->arr, r0, c->H, c->W,
            c->t_lo, c->t_hi, c->threshold, NULL, &er
        );
        if (st) {
            c->err_st[tid] = st;
            c->err_row[tid] = er;
        }
    }

    typedef struct {
        const char *buf;
        const size_t *beg;
        const size_t *end;
        int16_t *arr;
        Py_ssize_t row;
        Py_ssize_t parse_n;
        Py_ssize_t W;
        const uint64_t *t_lo;
        const uint64_t *t_hi;
        double threshold;
        int *err_st;
        Py_ssize_t *err_k;
    } hapla_sup_chunk_ctx_t;

    static void hapla_sup_chunk_worker(int tid, int nt, void *arg) {
        hapla_sup_chunk_ctx_t *c = (hapla_sup_chunk_ctx_t *)arg;
        Py_ssize_t k0 = (c->parse_n * tid) / nt;
        Py_ssize_t k1 = (c->parse_n * (tid + 1)) / nt;
        c->err_st[tid] = 0;
        c->err_k[tid] = c->parse_n;
        for (Py_ssize_t k = k0; k < k1; k++) {
            int st = hapla_parse_support_line(
                c->buf + c->beg[k], c->buf + c->end[k],
                c->arr + (c->row + k) * c->W, c->W, c->t_lo, c->t_hi, c->threshold, NULL
            );
            if (st) {
                c->err_st[tid] = st;
                c->err_k[tid] = k;
                break;
            }
        }
    }

    // Returns: 0 OK, 1 IO error, 2 dimension mismatch, 3 invalid support value, 4 OOM
    static int hapla_apply_support_file(
        const char *path,
        int16_t *__restrict arr,
        Py_ssize_t H,
        Py_ssize_t W,
        double threshold,
        int threads,
        int use_omp
    ) {
        if (!isfinite(threshold) || threshold < 0.0 || threshold > 1.0) return 3;
        uint64_t t_lo[16], t_hi[16];
        for (int f = 0; f < 16; f++) {
            double s = threshold * HAPLA_POW10[f];
            double fl = floor(s);
            t_lo[f] = (fl >= 1.0) ? (uint64_t)(fl - 1.0) : 0ULL;
            t_hi[f] = (uint64_t)ceil(s) + 1ULL;
        }
        FILE *fp = fopen(path, "rb");
        if (!fp) return 1;
        int nt = hapla_clamp_threads(threads, use_omp);
        if ((Py_ssize_t)nt > H) nt = (int)H;
        if (nt < 1) nt = 1;
        size_t fsize = 0;
        const char *mapped = hapla_try_mmap_file(fp, &fsize);
        if (mapped) {
            int status = 0;
            if (nt > 1 && H >= 16) {
                size_t sbeg[256], send[256];
                Py_ssize_t srows[256], srow0[256], total_rows = 0;
                int ns = hapla_partition_mmap(
                    mapped, fsize, nt, use_omp, sbeg, send, srows, srow0, &total_rows
                );
                int err_st[256];
                Py_ssize_t err_row[256];
                hapla_sup_mmap_ctx_t ctx = {
                    mapped, sbeg, send, srow0, arr, H, W, t_lo, t_hi, threshold, err_st, err_row
                };
                if (use_omp) {
                    #pragma omp parallel for schedule(static) num_threads(ns)
                    for (int t = 0; t < ns; t++) {
                        hapla_sup_mmap_worker(t, ns, &ctx);
                    }
                } else {
                    hapla_pfor(ns, hapla_sup_mmap_worker, &ctx);
                }
                Py_ssize_t best_row = H;
                int best_st = 0;
                for (int t = 0; t < ns; t++) {
                    if (err_st[t] && err_row[t] < best_row) {
                        best_row = err_row[t];
                        best_st = err_st[t];
                    }
                }
                status = best_st ? best_st : (total_rows == H ? 0 : 2);
            } else {
                Py_ssize_t r = 0;
                status = hapla_scan_support_span(
                    mapped, 0, fsize, arr, 0, H, W, t_lo, t_hi, threshold, &r, NULL
                );
                if (status == 0 && r != H) status = 2;
            }
            munmap((void *)mapped, fsize);
            fclose(fp);
            return status;
        }
        size_t cap = (nt > 1 && H >= 16) ? (32u * 1024u * 1024u) : (1024u * 1024u);
        char *buf = (char *)malloc(cap);
        if (!buf) { fclose(fp); return 4; }
        hapla_lines_t ls = {NULL, NULL, 0, 0};
        size_t rem = 0;
        Py_ssize_t row = 0;
        int status = 0, eof = 0;

        while (!status) {
            size_t want = cap - rem;
            size_t got = fread(buf + rem, 1, want, fp);
            size_t len = rem + got;
            if (got < want) {
                if (ferror(fp)) { status = 1; break; }
                eof = 1;
            }
            if (len == 0) break;
            size_t work_end = len;
            if (!eof) {
                size_t scan = len;
                while (scan > 0 && buf[scan - 1] != '\n') scan--;
                if (scan == 0) {
                    size_t ncap = cap * 2;
                    char *nb = (char *)realloc(buf, ncap);
                    if (!nb) { status = 4; break; }
                    buf = nb;
                    cap = ncap;
                    rem = len;
                    continue;
                }
                work_end = scan;
            }
            if (hapla_split_chunk_lines(buf, work_end, &ls) != 0) { status = 4; break; }
            if (ls.len > 0) {
                Py_ssize_t parse_n = (row + ls.len > H) ? (H - row) : ls.len;
                int do_par = (nt > 1 && parse_n >= 4 && (use_omp || parse_n * W >= 65536));
                if (do_par) {
                    int nuse = (Py_ssize_t)nt > parse_n ? (int)parse_n : nt;
                    int err_st[256];
                    Py_ssize_t err_k[256];
                    hapla_sup_chunk_ctx_t ctx = {
                        buf, ls.beg, ls.end, arr, row, parse_n, W, t_lo, t_hi, threshold,
                        err_st, err_k
                    };
                    if (use_omp) {
                        #pragma omp parallel for schedule(static) num_threads(nuse)
                        for (int t = 0; t < nuse; t++) {
                            hapla_sup_chunk_worker(t, nuse, &ctx);
                        }
                    } else {
                        hapla_pfor(nuse, hapla_sup_chunk_worker, &ctx);
                    }
                    Py_ssize_t best_k = parse_n;
                    int best_st = 0;
                    for (int t = 0; t < nuse; t++) {
                        if (err_st[t] && err_k[t] < best_k) {
                            best_k = err_k[t];
                            best_st = err_st[t];
                        }
                    }
                    if (best_st) status = best_st;
                } else {
                    for (Py_ssize_t k = 0; k < parse_n; k++) {
                        status = hapla_parse_support_line(
                            buf + ls.beg[k], buf + ls.end[k],
                            arr + (row + k) * W, W, t_lo, t_hi, threshold, NULL
                        );
                        if (status) break;
                    }
                }
                if (!status && row + ls.len > H) status = 2;
                row += ls.len;
            }
            rem = len - work_end;
            if (rem > 0) memmove(buf, buf + work_end, rem);
            if (eof) break;
        }
        if (status == 0 && row != H) status = 2;
        free(ls.beg);
        free(ls.end);
        free(buf);
        fclose(fp);
        return status;
    }

    #if HAPLA_AVX2
    HAPLA_TARGET_AVX2
    static void hapla_filter_hom_row_avx2(int16_t *__restrict r0, int16_t *__restrict r1, Py_ssize_t W) {
        Py_ssize_t w = 0;
        __m256i zero = _mm256_setzero_si256();
        __m256i neg1 = _mm256_set1_epi16(-1);
        for (; w + 16 <= W; w += 16) {
            __m256i v0 = _mm256_loadu_si256((const __m256i *)(r0 + w));
            __m256i v1 = _mm256_loadu_si256((const __m256i *)(r1 + w));
            __m256i keep = _mm256_andnot_si256(_mm256_cmpgt_epi16(zero, v0), _mm256_cmpeq_epi16(v0, v1));
            __m256i res = _mm256_or_si256(v0, _mm256_andnot_si256(keep, neg1));
            _mm256_storeu_si256((__m256i *)(r0 + w), res);
            _mm256_storeu_si256((__m256i *)(r1 + w), res);
        }
        for (; w < W; w++) {
            int16_t a = r0[w];
            if (a < 0 || a != r1[w]) { r0[w] = -1; r1[w] = -1; }
        }
    }
    #endif

    static inline void hapla_filter_hom_row(
        int16_t *__restrict r0, int16_t *__restrict r1, Py_ssize_t W, int use_avx2
    ) {
        #if HAPLA_AVX2
        if (use_avx2 && W >= 16) {
            hapla_filter_hom_row_avx2(r0, r1, W);
            return;
        }
        #else
        (void)use_avx2;
        #endif
        Py_ssize_t w = 0;
        #if HAPLA_NEON
        int16x8_t zero = vdupq_n_s16(0);
        int16x8_t neg1 = vdupq_n_s16(-1);
        for (; w + 8 <= W; w += 8) {
            int16x8_t v0 = vld1q_s16(r0 + w);
            int16x8_t v1 = vld1q_s16(r1 + w);
            uint16x8_t keep = vandq_u16(vcgeq_s16(v0, zero), vceqq_s16(v0, v1));
            int16x8_t res = vbslq_s16(keep, v0, neg1);
            vst1q_s16(r0 + w, res);
            vst1q_s16(r1 + w, res);
        }
        #elif HAPLA_SSE2
        __m128i zero = _mm_setzero_si128();
        __m128i neg1 = _mm_set1_epi16(-1);
        for (; w + 8 <= W; w += 8) {
            __m128i v0 = _mm_loadu_si128((const __m128i *)(r0 + w));
            __m128i v1 = _mm_loadu_si128((const __m128i *)(r1 + w));
            __m128i keep = _mm_andnot_si128(_mm_cmpgt_epi16(zero, v0), _mm_cmpeq_epi16(v0, v1));
            __m128i res = _mm_or_si128(v0, _mm_andnot_si128(keep, neg1));
            _mm_storeu_si128((__m128i *)(r0 + w), res);
            _mm_storeu_si128((__m128i *)(r1 + w), res);
        }
        #endif
        for (; w < W; w++) {
            int16_t a = r0[w];
            if (a < 0 || a != r1[w]) { r0[w] = -1; r1[w] = -1; }
        }
    }

    typedef struct {
        int16_t *arr;
        Py_ssize_t N;
        Py_ssize_t W;
        int use_avx2;
    } hapla_hom_ctx_t;

    static void hapla_hom_worker(int tid, int nt, void *arg) {
        hapla_hom_ctx_t *c = (hapla_hom_ctx_t *)arg;
        Py_ssize_t i0 = (c->N * tid) / nt;
        Py_ssize_t i1 = (c->N * (tid + 1)) / nt;
        for (Py_ssize_t i = i0; i < i1; i++) {
            hapla_filter_hom_row(
                c->arr + (2 * i) * c->W, c->arr + (2 * i + 1) * c->W, c->W, c->use_avx2
            );
        }
    }

    static void hapla_filter_homozygous(
        int16_t *__restrict arr, Py_ssize_t N, Py_ssize_t W, int threads, int use_omp
    ) {
        if (N <= 0 || W <= 0) return;
        int nt = hapla_clamp_threads(threads, use_omp);
        if ((Py_ssize_t)nt > N) nt = (int)N;
        if (nt < 1) nt = 1;
        int use_avx2 = hapla_has_avx2();
        if (nt > 1 && N >= 16 && (use_omp || N * W >= 32768)) {
            if (use_omp) {
                #pragma omp parallel for schedule(static) num_threads(nt)
                for (Py_ssize_t i = 0; i < N; i++) {
                    hapla_filter_hom_row(
                        arr + (2 * i) * W, arr + (2 * i + 1) * W, W, use_avx2
                    );
                }
            } else {
                hapla_hom_ctx_t ctx = { arr, N, W, use_avx2 };
                hapla_pfor(nt, hapla_hom_worker, &ctx);
            }
        } else {
            for (Py_ssize_t i = 0; i < N; i++) {
                hapla_filter_hom_row(arr + (2 * i) * W, arr + (2 * i + 1) * W, W, use_avx2);
            }
        }
    }

    static inline void hapla_filter_tracts_row(
        int16_t *__restrict row,
        Py_ssize_t W,
        Py_ssize_t min_len,
        const int64_t *__restrict breaks,
        Py_ssize_t n_breaks,
        const int64_t *__restrict beg_bp,
        const int64_t *__restrict end_bp,
        int64_t min_bp,
        int use_bp
    ) {
        Py_ssize_t seg_beg = 0;
        for (Py_ssize_t b = 0; b <= n_breaks; b++) {
            Py_ssize_t seg_end = (b < n_breaks) ? (Py_ssize_t)breaks[b] : W;
            if (seg_end > W) seg_end = W;
            if (seg_end <= seg_beg) continue;
            Py_ssize_t run_beg = seg_beg;
            int16_t cur = row[seg_beg];
            for (Py_ssize_t w = seg_beg + 1; w <= seg_end; w++) {
                if (w == seg_end || row[w] != cur) {
                    int short_run = (w - run_beg) < min_len;
                    if (!short_run && use_bp) {
                        short_run = end_bp[w - 1] - beg_bp[run_beg] < min_bp;
                    }
                    if (cur != -1 && short_run) {
                        for (Py_ssize_t t = run_beg; t < w; t++) row[t] = -1;
                    }
                    if (w < seg_end) {
                        run_beg = w;
                        cur = row[w];
                    }
                }
            }
            seg_beg = seg_end;
        }
    }

    typedef struct {
        int16_t *arr;
        Py_ssize_t H;
        Py_ssize_t W;
        Py_ssize_t min_len;
        const int64_t *breaks;
        Py_ssize_t n_breaks;
        const int64_t *beg_bp;
        const int64_t *end_bp;
        int64_t min_bp;
        int use_bp;
    } hapla_tracts_ctx_t;

    static void hapla_tracts_worker(int tid, int nt, void *arg) {
        hapla_tracts_ctx_t *c = (hapla_tracts_ctx_t *)arg;
        Py_ssize_t h0 = (c->H * tid) / nt;
        Py_ssize_t h1 = (c->H * (tid + 1)) / nt;
        for (Py_ssize_t h = h0; h < h1; h++) {
            hapla_filter_tracts_row(
                c->arr + h * c->W, c->W, c->min_len, c->breaks, c->n_breaks,
                c->beg_bp, c->end_bp, c->min_bp, c->use_bp
            );
        }
    }

    static void hapla_filter_tracts(
        int16_t *__restrict arr,
        Py_ssize_t H,
        Py_ssize_t W,
        Py_ssize_t min_len,
        const int64_t *__restrict breaks,
        Py_ssize_t n_breaks,
        const int64_t *__restrict beg_bp,
        const int64_t *__restrict end_bp,
        int64_t min_bp,
        int threads,
        int use_omp
    ) {
        int use_bp = beg_bp != NULL && end_bp != NULL && min_bp > 0;
        if ((min_len <= 1 && !use_bp) || W <= 0 || H <= 0) return;
        int nt = hapla_clamp_threads(threads, use_omp);
        if ((Py_ssize_t)nt > H) nt = (int)H;
        if (nt < 1) nt = 1;
        if (nt > 1 && H >= 16 && (use_omp || H * W >= 65536)) {
            if (use_omp) {
                #pragma omp parallel for schedule(static) num_threads(nt)
                for (Py_ssize_t h = 0; h < H; h++) {
                    hapla_filter_tracts_row(
                        arr + h * W, W, min_len, breaks, n_breaks, beg_bp, end_bp, min_bp, use_bp
                    );
                }
            } else {
                hapla_tracts_ctx_t ctx = {
                    arr, H, W, min_len, breaks, n_breaks, beg_bp, end_bp, min_bp, use_bp
                };
                hapla_pfor(nt, hapla_tracts_worker, &ctx);
            }
        } else {
            for (Py_ssize_t h = 0; h < H; h++) {
                hapla_filter_tracts_row(
                    arr + h * W, W, min_len, breaks, n_breaks, beg_bp, end_bp, min_bp, use_bp
                );
            }
        }
    }

    static const char HAPLA_VCF_DIG2[201] =
        "0001020304050607080910111213141516171819"
        "2021222324252627282930313233343536373839"
        "4041424344454647484950515253545556575859"
        "6061626364656667686970717273747576777879"
        "8081828384858687888990919293949596979899";

    static const char HAPLA_NEG1_16[] =
        "-1 -1 -1 -1 -1 -1 -1 -1 -1 -1 -1 -1 -1 -1 -1 -1 ";

    static inline size_t hapla_format_path_one(int v, char *__restrict dst, size_t pos) {
        if (v >= 0 && v < 10) {
            dst[pos++] = (char)('0' + v);
        } else if (v == -1) {
            dst[pos++] = '-';
            dst[pos++] = '1';
        } else if (v >= 10 && v < 100) {
            memcpy(dst + pos, HAPLA_VCF_DIG2 + 2 * v, 2);
            pos += 2;
        } else if (v >= 100 && v < 256) {
            int h_d = v / 100;
            int r_d = v - h_d * 100;
            dst[pos++] = (char)('0' + h_d);
            memcpy(dst + pos, HAPLA_VCF_DIG2 + 2 * r_d, 2);
            pos += 2;
        } else {
            int n = snprintf(dst + pos, 16, "%d", v);
            if (n < 0 || n >= 16) return (size_t)-1;
            pos += (size_t)n;
        }
        dst[pos++] = ' ';
        return pos;
    }

    #if HAPLA_AVX2
    HAPLA_TARGET_AVX2
    static size_t hapla_format_path_row_avx2(
        const int16_t *__restrict row, Py_ssize_t W, char *__restrict dst
    ) {
        if (W == 0) { dst[0] = '\n'; return 1; }
        Py_ssize_t w = 0;
        size_t pos = 0;
        __m256i v_zero = _mm256_setzero_si256();
        __m256i v_neg1 = _mm256_set1_epi16(-1);
        __m256i v_10 = _mm256_set1_epi16(10);
        __m256i v_0 = _mm256_set1_epi16('0');
        __m256i v_sp = _mm256_set1_epi16(0x2000);
        while (w < W) {
            while (w + 16 <= W) {
                __m256i v = _mm256_loadu_si256((const __m256i *)(row + w));
                __m256i ok = _mm256_andnot_si256(
                    _mm256_cmpgt_epi16(v_zero, v), _mm256_cmpgt_epi16(v_10, v)
                );
                if (_mm256_movemask_epi8(ok) == -1) {
                    __m256i ascii = _mm256_or_si256(_mm256_add_epi16(v, v_0), v_sp);
                    _mm256_storeu_si256((__m256i *)(dst + pos), ascii);
                    w += 16;
                    pos += 32;
                } else if (_mm256_movemask_epi8(_mm256_cmpeq_epi16(v, v_neg1)) == -1) {
                    memcpy(dst + pos, HAPLA_NEG1_16, 48);
                    w += 16;
                    pos += 48;
                } else {
                    break;
                }
            }
            if (w >= W) break;
            pos = hapla_format_path_one((int)row[w++], dst, pos);
            if (pos == (size_t)-1) return (size_t)-1;
        }
        dst[pos - 1] = '\n';
        return pos;
    }
    #endif

    static size_t hapla_format_path_row(
        const int16_t *__restrict row, Py_ssize_t W, char *__restrict dst, int use_avx2
    ) {
        #if HAPLA_AVX2
        if (use_avx2 && W >= 16) {
            return hapla_format_path_row_avx2(row, W, dst);
        }
        #else
        (void)use_avx2;
        #endif
        if (W == 0) { dst[0] = '\n'; return 1; }
        Py_ssize_t w = 0;
        size_t pos = 0;
        #if HAPLA_NEON
        uint16x8_t v_10 = vdupq_n_u16(10);
        int16x8_t v_neg1 = vdupq_n_s16(-1);
        uint8x16_t v_0 = vdupq_n_u8('0');
        uint8x16_t v_sp = vdupq_n_u8(' ');
        while (w < W) {
            while (w + 16 <= W) {
                int16x8_t a = vld1q_s16(row + w);
                int16x8_t b = vld1q_s16(row + w + 8);
                uint16x8_t ok = vandq_u16(
                    vcltq_u16(vreinterpretq_u16_s16(a), v_10),
                    vcltq_u16(vreinterpretq_u16_s16(b), v_10)
                );
                if (vminvq_u16(ok) == 0xFFFFu) {
                    uint8x16_t d = vaddq_u8(
                        vcombine_u8(
                            vmovn_u16(vreinterpretq_u16_s16(a)),
                            vmovn_u16(vreinterpretq_u16_s16(b))
                        ),
                        v_0
                    );
                    uint8x16x2_t pair;
                    pair.val[0] = d;
                    pair.val[1] = v_sp;
                    vst2q_u8((uint8_t *)(dst + pos), pair);
                    w += 16;
                    pos += 32;
                } else if (vminvq_u16(vandq_u16(vceqq_s16(a, v_neg1), vceqq_s16(b, v_neg1))) == 0xFFFFu) {
                    memcpy(dst + pos, HAPLA_NEG1_16, 48);
                    w += 16;
                    pos += 48;
                } else {
                    break;
                }
            }
            if (w >= W) break;
            pos = hapla_format_path_one((int)row[w++], dst, pos);
            if (pos == (size_t)-1) return (size_t)-1;
        }
        #elif HAPLA_SSE2
        __m128i v_zero = _mm_setzero_si128();
        __m128i v_neg1 = _mm_set1_epi16(-1);
        __m128i v_10 = _mm_set1_epi16(10);
        __m128i v_0 = _mm_set1_epi16('0');
        __m128i v_sp = _mm_set1_epi16(0x2000);
        while (w < W) {
            while (w + 8 <= W) {
                __m128i v = _mm_loadu_si128((const __m128i *)(row + w));
                __m128i ok = _mm_andnot_si128(
                    _mm_cmpgt_epi16(v_zero, v), _mm_cmpgt_epi16(v_10, v)
                );
                if (_mm_movemask_epi8(ok) == 0xFFFF) {
                    __m128i ascii = _mm_or_si128(_mm_add_epi16(v, v_0), v_sp);
                    _mm_storeu_si128((__m128i *)(dst + pos), ascii);
                    w += 8;
                    pos += 16;
                } else if (_mm_movemask_epi8(_mm_cmpeq_epi16(v, v_neg1)) == 0xFFFF) {
                    memcpy(dst + pos, HAPLA_NEG1_16, 24);
                    w += 8;
                    pos += 24;
                } else {
                    break;
                }
            }
            if (w >= W) break;
            pos = hapla_format_path_one((int)row[w++], dst, pos);
            if (pos == (size_t)-1) return (size_t)-1;
        }
        #else
        for (; w < W; w++) {
            pos = hapla_format_path_one((int)row[w], dst, pos);
            if (pos == (size_t)-1) return (size_t)-1;
        }
        #endif
        dst[pos - 1] = '\n';
        return pos;
    }

    static int hapla_write_path_file(
        const char *path,
        const int16_t *__restrict arr,
        Py_ssize_t H,
        Py_ssize_t W,
        int threads
    ) {
        FILE *fp = fopen(path, "wb");
        if (!fp) return 1;
        setvbuf(fp, NULL, _IONBF, 0);
        int nt = hapla_clamp_threads(threads, 1);
        if ((Py_ssize_t)nt > H) nt = (int)H;
        if (nt < 1) nt = 1;
        int use_avx2 = hapla_has_avx2();
        size_t row_cap = (size_t)W * 7u + 16u;
        int err = 0;

        if (nt > 1 && H >= 16 && W > 0) {
            Py_ssize_t per_t = (Py_ssize_t)((32u * 1024u * 1024u) / ((size_t)nt * row_cap));
            if (per_t < 1) per_t = 1;
            if (per_t > 64) per_t = 64;
            Py_ssize_t batch = per_t * nt;
            if (batch > H) {
                batch = H;
                per_t = (batch + nt - 1) / nt;
            }
            size_t t_cap = (size_t)per_t * row_cap;
            char *buf = (char *)malloc((size_t)nt * t_cap);
            size_t *t_lens = (size_t *)malloc((size_t)nt * sizeof(size_t));
            if (!buf || !t_lens) {
                free(buf); free(t_lens); fclose(fp); return 2;
            }
            for (Py_ssize_t h0 = 0; h0 < H && !err; h0 += batch) {
                Py_ssize_t cur = (h0 + batch <= H) ? batch : (H - h0);
                int ferr = 0;
                #pragma omp parallel for schedule(static) num_threads(nt)
                for (int t = 0; t < nt; t++) {
                    Py_ssize_t k0 = (cur * t) / nt;
                    Py_ssize_t k1 = (cur * (t + 1)) / nt;
                    char *dst = buf + (size_t)t * t_cap;
                    size_t pos = 0;
                    for (Py_ssize_t k = k0; k < k1; k++) {
                        size_t n = hapla_format_path_row(
                            arr + (h0 + k) * W, W, dst + pos, use_avx2
                        );
                        if (n == (size_t)-1) {
                            #pragma omp atomic write
                            ferr = 1;
                            break;
                        }
                        pos += n;
                    }
                    t_lens[t] = pos;
                }
                if (ferr) { err = 1; break; }
                for (int t = 0; t < nt; t++) {
                    if (t_lens[t] > 0 && fwrite(buf + (size_t)t * t_cap, 1, t_lens[t], fp) != t_lens[t]) {
                        err = 1;
                        break;
                    }
                }
            }
            free(buf);
            free(t_lens);
        } else {
            size_t cap = row_cap > (1024u * 1024u) ? row_cap : (1024u * 1024u);
            char *buf = (char *)malloc(cap);
            if (!buf) { fclose(fp); return 2; }
            size_t pos = 0;
            for (Py_ssize_t h = 0; h < H && !err; h++) {
                if (pos + row_cap > cap) {
                    if (pos > 0 && fwrite(buf, 1, pos, fp) != pos) { err = 1; break; }
                    pos = 0;
                }
                size_t n = hapla_format_path_row(
                    W > 0 ? arr + h * W : NULL, W, buf + pos, use_avx2
                );
                if (n == (size_t)-1) { err = 1; break; }
                pos += n;
            }
            if (!err && pos > 0 && fwrite(buf, 1, pos, fp) != pos) err = 1;
            free(buf);
        }
        if (fclose(fp) != 0) err = 1;
        return err;
    }

    static inline void hapla_deconv_weights_row(
        const int16_t *__restrict r0,
        const int16_t *__restrict r1,
        const int64_t *__restrict widths,
        int64_t *__restrict cnt,
        Py_ssize_t W,
        Py_ssize_t K
    ) {
        int16_t prev0 = r0[0];
        int16_t prev1 = r1[0];
        int64_t run0 = widths[0];
        int64_t run1 = run0;
        for (Py_ssize_t w = 1; w < W; w++) {
            int64_t ww = widths[w];
            int16_t k0 = r0[w];
            if (k0 == prev0) {
                run0 += ww;
            } else {
                if (prev0 >= 0 && (Py_ssize_t)prev0 < K) cnt[prev0] += run0;
                prev0 = k0;
                run0 = ww;
            }
            int16_t k1 = r1[w];
            if (k1 == prev1) {
                run1 += ww;
            } else {
                if (prev1 >= 0 && (Py_ssize_t)prev1 < K) cnt[prev1] += run1;
                prev1 = k1;
                run1 = ww;
            }
        }
        if (prev0 >= 0 && (Py_ssize_t)prev0 < K) cnt[prev0] += run0;
        if (prev1 >= 0 && (Py_ssize_t)prev1 < K) cnt[prev1] += run1;
    }

    typedef struct {
        const int16_t *ancestry;
        const int64_t *widths;
        int64_t *counts;
        Py_ssize_t N;
        Py_ssize_t W;
        Py_ssize_t K;
    } hapla_wt_ctx_t;

    static void hapla_wt_worker(int tid, int nt, void *arg) {
        hapla_wt_ctx_t *c = (hapla_wt_ctx_t *)arg;
        Py_ssize_t i0 = (c->N * tid) / nt;
        Py_ssize_t i1 = (c->N * (tid + 1)) / nt;
        for (Py_ssize_t i = i0; i < i1; i++) {
            hapla_deconv_weights_row(
                c->ancestry + (2 * i) * c->W, c->ancestry + (2 * i + 1) * c->W,
                c->widths, c->counts + i * c->K, c->W, c->K
            );
        }
    }

    static void hapla_deconv_weights(
        const int16_t *__restrict ancestry,
        const int64_t *__restrict widths,
        int64_t *__restrict counts,
        Py_ssize_t N,
        Py_ssize_t W,
        Py_ssize_t K,
        int threads,
        int use_omp
    ) {
        if (N <= 0 || W <= 0 || K <= 0) return;
        int nt = hapla_clamp_threads(threads, use_omp);
        if ((Py_ssize_t)nt > N) nt = (int)N;
        if (nt < 1) nt = 1;
        if (nt > 1 && N >= 16 && (use_omp || N * W >= 32768)) {
            if (use_omp) {
                #pragma omp parallel for schedule(static) num_threads(nt)
                for (Py_ssize_t i = 0; i < N; i++) {
                    hapla_deconv_weights_row(
                        ancestry + (2 * i) * W, ancestry + (2 * i + 1) * W,
                        widths, counts + i * K, W, K
                    );
                }
            } else {
                hapla_wt_ctx_t ctx = { ancestry, widths, counts, N, W, K };
                hapla_pfor(nt, hapla_wt_worker, &ctx);
            }
        } else {
            for (Py_ssize_t i = 0; i < N; i++) {
                hapla_deconv_weights_row(
                    ancestry + (2 * i) * W, ancestry + (2 * i + 1) * W,
                    widths, counts + i * K, W, K
                );
            }
        }
    }

    static inline void hapla_expand_strip(
        const uint8_t *__restrict lbl_ptr,
        const int16_t *__restrict anc_ptr,
        const int32_t *__restrict copy_of,
        uint8_t *__restrict out_ptr,
        Py_ssize_t i_beg,
        Py_ssize_t i_end,
        Py_ssize_t w0,
        Py_ssize_t wb,
        Py_ssize_t S,
        Py_ssize_t beg,
        Py_ssize_t off,
        Py_ssize_t lbl_stride,
        Py_ssize_t anc_stride,
        Py_ssize_t out_stride,
        Py_ssize_t K_span
    ) {
        int16_t abuf[32][128];
        for (Py_ssize_t i0 = i_beg; i0 < i_end; i0 += 64) {
            Py_ssize_t ib = (i0 + 64 <= i_end) ? 64 : (i_end - i0);
            for (Py_ssize_t ii = 0; ii < ib; ii++) {
                Py_ssize_t i = i0 + ii;
                const int16_t *ar0 = anc_ptr + (2 * i) * anc_stride + beg + w0;
                const int16_t *ar1 = anc_ptr + (2 * i + 1) * anc_stride + beg + w0;
                for (Py_ssize_t w = 0; w < wb; w++) {
                    abuf[w][2 * ii] = ar0[w];
                    abuf[w][2 * ii + 1] = ar1[w];
                }
            }
            for (Py_ssize_t w = 0; w < wb; w++) {
                const uint8_t *lp = lbl_ptr + (w0 + w) * lbl_stride + 2 * i0;
                uint8_t *op = out_ptr + (w0 + w) * out_stride + off;
                const int16_t *aw = abuf[w];
                for (Py_ssize_t ii = 0; ii < ib; ii++) {
                    const int32_t *cmap = copy_of + (i0 + ii) * K_span;
                    int16_t a0 = aw[2 * ii];
                    if (a0 >= 0 && (Py_ssize_t)a0 < K_span) {
                        int32_t dst_j = cmap[a0];
                        if (dst_j >= 0 && (Py_ssize_t)dst_j < S) {
                            op[2 * dst_j] = lp[2 * ii];
                        }
                    }
                    int16_t a1 = aw[2 * ii + 1];
                    if (a1 >= 0 && (Py_ssize_t)a1 < K_span) {
                        int32_t dst_j = cmap[a1];
                        if (dst_j >= 0 && (Py_ssize_t)dst_j < S) {
                            op[2 * dst_j + 1] = lp[2 * ii + 1];
                        }
                    }
                }
            }
        }
    }

    typedef struct {
        const uint8_t *lbl_ptr;
        const int16_t *anc_ptr;
        const int32_t *copy_of;
        uint8_t *out_ptr;
        Py_ssize_t N;
        Py_ssize_t W;
        Py_ssize_t S;
        Py_ssize_t beg;
        Py_ssize_t off;
        Py_ssize_t lbl_stride;
        Py_ssize_t anc_stride;
        Py_ssize_t out_stride;
        Py_ssize_t K_span;
        Py_ssize_t tile;
        Py_ssize_t ntiles;
        int include_original;
    } hapla_exp_ctx_t;

    static void hapla_exp_w_worker(int tid, int nt, void *arg) {
        hapla_exp_ctx_t *c = (hapla_exp_ctx_t *)arg;
        Py_ssize_t t0 = (c->ntiles * tid) / nt;
        Py_ssize_t t1 = (c->ntiles * (tid + 1)) / nt;
        for (Py_ssize_t t = t0; t < t1; t++) {
            Py_ssize_t w0 = t * c->tile;
            Py_ssize_t wb = (w0 + c->tile <= c->W) ? c->tile : (c->W - w0);
            for (Py_ssize_t w = 0; w < wb; w++) {
                uint8_t *op = c->out_ptr + (w0 + w) * c->out_stride;
                if (c->include_original && c->off > 0) {
                    memcpy(op, c->lbl_ptr + (w0 + w) * c->lbl_stride, (size_t)c->off);
                }
                memset(op + c->off, 255, (size_t)(2 * c->S));
            }
            hapla_expand_strip(
                c->lbl_ptr, c->anc_ptr, c->copy_of, c->out_ptr, 0, c->N, w0, wb,
                c->S, c->beg, c->off, c->lbl_stride, c->anc_stride, c->out_stride, c->K_span
            );
        }
    }

    static void hapla_exp_2d_init_worker(int tid, int nt, void *arg) {
        hapla_exp_ctx_t *c = (hapla_exp_ctx_t *)arg;
        Py_ssize_t w0 = (c->W * tid) / nt;
        Py_ssize_t w1 = (c->W * (tid + 1)) / nt;
        for (Py_ssize_t w = w0; w < w1; w++) {
            uint8_t *op = c->out_ptr + w * c->out_stride;
            if (c->include_original && c->off > 0) {
                memcpy(op, c->lbl_ptr + w * c->lbl_stride, (size_t)c->off);
            }
            memset(op + c->off, 255, (size_t)(2 * c->S));
        }
    }

    static void hapla_exp_2d_scatter_worker(int tid, int nt, void *arg) {
        hapla_exp_ctx_t *c = (hapla_exp_ctx_t *)arg;
        Py_ssize_t n_istrip = (c->N + 255) / 256;
        Py_ssize_t total = c->W * n_istrip;
        Py_ssize_t k0 = (total * tid) / nt;
        Py_ssize_t k1 = (total * (tid + 1)) / nt;
        for (Py_ssize_t k = k0; k < k1; k++) {
            Py_ssize_t w = k / n_istrip;
            Py_ssize_t is = k % n_istrip;
            Py_ssize_t ib0 = is * 256;
            Py_ssize_t ib1 = (ib0 + 256 <= c->N) ? (ib0 + 256) : c->N;
            hapla_expand_strip(
                c->lbl_ptr, c->anc_ptr, c->copy_of, c->out_ptr, ib0, ib1, w, 1,
                c->S, c->beg, c->off, c->lbl_stride, c->anc_stride, c->out_stride, c->K_span
            );
        }
    }

    static void hapla_expand_deconv_map(
        const uint8_t *__restrict lbl_ptr,
        const int16_t *__restrict anc_ptr,
        const int32_t *__restrict copy_of,
        uint8_t *__restrict out_ptr,
        Py_ssize_t N,
        Py_ssize_t W,
        Py_ssize_t S,
        Py_ssize_t beg,
        Py_ssize_t off,
        Py_ssize_t lbl_stride,
        Py_ssize_t anc_stride,
        Py_ssize_t out_stride,
        Py_ssize_t K_span,
        int include_original,
        int threads,
        int use_omp
    ) {
        int nt = hapla_clamp_threads(threads, use_omp);
        if (nt > 1 && W < (Py_ssize_t)nt && N >= 256 && (use_omp || W * N >= 65536)) {
            int init_nt = (Py_ssize_t)nt > W ? (int)W : nt;
            Py_ssize_t n_istrip = (N + 255) / 256;
            Py_ssize_t total = W * n_istrip;
            int sc_nt = (Py_ssize_t)nt > total ? (int)total : nt;
            hapla_exp_ctx_t ctx = {
                lbl_ptr, anc_ptr, copy_of, out_ptr, N, W, S, beg, off,
                lbl_stride, anc_stride, out_stride, K_span, 1, W, include_original
            };
            if (use_omp) {
                #pragma omp parallel for schedule(static) num_threads(init_nt) if(init_nt > 1)
                for (int t = 0; t < init_nt; t++) {
                    hapla_exp_2d_init_worker(t, init_nt, &ctx);
                }
                #pragma omp parallel for schedule(static) num_threads(sc_nt) if(sc_nt > 1)
                for (int t = 0; t < sc_nt; t++) {
                    hapla_exp_2d_scatter_worker(t, sc_nt, &ctx);
                }
            } else {
                hapla_pfor(init_nt, hapla_exp_2d_init_worker, &ctx);
                hapla_pfor(sc_nt, hapla_exp_2d_scatter_worker, &ctx);
            }
            return;
        }
        Py_ssize_t tile = 32;
        if (nt > 1 && (W + tile - 1) / tile < (Py_ssize_t)nt) {
            tile = (W + nt - 1) / nt;
            if (tile < 1) tile = 1;
        }
        Py_ssize_t ntiles = (W + tile - 1) / tile;
        if ((Py_ssize_t)nt > ntiles) nt = (int)ntiles;
        if (nt < 1) nt = 1;
        hapla_exp_ctx_t ctx = {
            lbl_ptr, anc_ptr, copy_of, out_ptr, N, W, S, beg, off,
            lbl_stride, anc_stride, out_stride, K_span, tile, ntiles, include_original
        };
        if (nt > 1 && (use_omp || W * N >= 65536)) {
            if (use_omp) {
                #pragma omp parallel for schedule(static) num_threads(nt)
                for (int t = 0; t < nt; t++) {
                    hapla_exp_w_worker(t, nt, &ctx);
                }
            } else {
                hapla_pfor(nt, hapla_exp_w_worker, &ctx);
            }
        } else {
            hapla_exp_w_worker(0, 1, &ctx);
        }
    }

    static inline void hapla_reset_gt8_u16(
        int8_t *__restrict gt8,
        const uint16_t *__restrict pair_dst,
        Py_ssize_t n_pair,
        const uint16_t *__restrict sgl_dst,
        Py_ssize_t n_sgl
    ) {
        #if HAPLA_VCF_LE
        uint16_t miss = 0x0100u;
        for (Py_ssize_t m = 0; m < n_pair; m++) {
            memcpy(gt8 + 2 * (Py_ssize_t)pair_dst[m], &miss, 2);
        }
        #else
        for (Py_ssize_t m = 0; m < n_pair; m++) {
            Py_ssize_t d = 2 * (Py_ssize_t)pair_dst[m];
            gt8[d] = 0;
            gt8[d + 1] = 1;
        }
        #endif
        for (Py_ssize_t m = 0; m < n_sgl; m++) {
            Py_ssize_t d = (Py_ssize_t)sgl_dst[m];
            gt8[d] = (int8_t)(d & 1);
        }
    }

    static inline void hapla_reset_gt8_i32(
        int8_t *__restrict gt8,
        const int32_t *__restrict pair_dst,
        Py_ssize_t n_pair,
        const int32_t *__restrict sgl_dst,
        Py_ssize_t n_sgl
    ) {
        #if HAPLA_VCF_LE
        uint16_t miss = 0x0100u;
        for (Py_ssize_t m = 0; m < n_pair; m++) {
            memcpy(gt8 + 2 * (Py_ssize_t)pair_dst[m], &miss, 2);
        }
        #else
        for (Py_ssize_t m = 0; m < n_pair; m++) {
            Py_ssize_t d = 2 * (Py_ssize_t)pair_dst[m];
            gt8[d] = 0;
            gt8[d + 1] = 1;
        }
        #endif
        for (Py_ssize_t m = 0; m < n_sgl; m++) {
            Py_ssize_t d = (Py_ssize_t)sgl_dst[m];
            gt8[d] = (int8_t)(d & 1);
        }
    }

    static inline void hapla_scatter_gt8_u16(
        const int8_t *__restrict raw,
        int8_t *__restrict gt8,
        const uint16_t *__restrict pair_src,
        const uint16_t *__restrict pair_dst,
        Py_ssize_t n_pair,
        const uint16_t *__restrict sgl_src,
        const uint16_t *__restrict sgl_dst,
        Py_ssize_t n_sgl
    ) {
        #if HAPLA_VCF_LE
        for (Py_ssize_t m = 0; m < n_pair; m++) {
            uint16_t v;
            memcpy(&v, raw + 2 * (Py_ssize_t)pair_src[m], 2);
            v = (uint16_t)((v & 0xFEFEu) | 0x0100u);
            memcpy(gt8 + 2 * (Py_ssize_t)pair_dst[m], &v, 2);
        }
        #else
        for (Py_ssize_t m = 0; m < n_pair; m++) {
            Py_ssize_t si = 2 * (Py_ssize_t)pair_src[m];
            Py_ssize_t di = 2 * (Py_ssize_t)pair_dst[m];
            gt8[di] = (int8_t)(raw[si] & ~1);
            gt8[di + 1] = (int8_t)((raw[si + 1] & ~1) | 1);
        }
        #endif
        for (Py_ssize_t m = 0; m < n_sgl; m++) {
            Py_ssize_t d = (Py_ssize_t)sgl_dst[m];
            gt8[d] = (int8_t)((raw[sgl_src[m]] & ~1) | (d & 1));
        }
    }

    static inline void hapla_scatter_gt8_i32(
        const int8_t *__restrict raw,
        int8_t *__restrict gt8,
        const int32_t *__restrict pair_src,
        const int32_t *__restrict pair_dst,
        Py_ssize_t n_pair,
        const int32_t *__restrict sgl_src,
        const int32_t *__restrict sgl_dst,
        Py_ssize_t n_sgl
    ) {
        #if HAPLA_VCF_LE
        for (Py_ssize_t m = 0; m < n_pair; m++) {
            uint16_t v;
            memcpy(&v, raw + 2 * (Py_ssize_t)pair_src[m], 2);
            v = (uint16_t)((v & 0xFEFEu) | 0x0100u);
            memcpy(gt8 + 2 * (Py_ssize_t)pair_dst[m], &v, 2);
        }
        #else
        for (Py_ssize_t m = 0; m < n_pair; m++) {
            Py_ssize_t si = 2 * (Py_ssize_t)pair_src[m];
            Py_ssize_t di = 2 * (Py_ssize_t)pair_dst[m];
            gt8[di] = (int8_t)(raw[si] & ~1);
            gt8[di + 1] = (int8_t)((raw[si + 1] & ~1) | 1);
        }
        #endif
        for (Py_ssize_t m = 0; m < n_sgl; m++) {
            Py_ssize_t d = (Py_ssize_t)sgl_dst[m];
            gt8[d] = (int8_t)((raw[sgl_src[m]] & ~1) | (d & 1));
        }
    }

    static inline void hapla_scatter_gt32_u16(
        const int32_t *__restrict raw,
        int8_t *__restrict gt8,
        const uint16_t *__restrict pair_src,
        const uint16_t *__restrict pair_dst,
        Py_ssize_t n_pair,
        const uint16_t *__restrict sgl_src,
        const uint16_t *__restrict sgl_dst,
        Py_ssize_t n_sgl
    ) {
        for (Py_ssize_t m = 0; m < n_pair; m++) {
            Py_ssize_t si = 2 * (Py_ssize_t)pair_src[m];
            Py_ssize_t di = 2 * (Py_ssize_t)pair_dst[m];
            gt8[di] = (int8_t)(raw[si] & ~1);
            gt8[di + 1] = (int8_t)((raw[si + 1] & ~1) | 1);
        }
        for (Py_ssize_t m = 0; m < n_sgl; m++) {
            Py_ssize_t d = (Py_ssize_t)sgl_dst[m];
            gt8[d] = (int8_t)((raw[sgl_src[m]] & ~1) | (d & 1));
        }
    }

    static inline void hapla_scatter_gt32_i32(
        const int32_t *__restrict raw,
        int8_t *__restrict gt8,
        const int32_t *__restrict pair_src,
        const int32_t *__restrict pair_dst,
        Py_ssize_t n_pair,
        const int32_t *__restrict sgl_src,
        const int32_t *__restrict sgl_dst,
        Py_ssize_t n_sgl
    ) {
        for (Py_ssize_t m = 0; m < n_pair; m++) {
            Py_ssize_t si = 2 * (Py_ssize_t)pair_src[m];
            Py_ssize_t di = 2 * (Py_ssize_t)pair_dst[m];
            gt8[di] = (int8_t)(raw[si] & ~1);
            gt8[di + 1] = (int8_t)((raw[si + 1] & ~1) | 1);
        }
        for (Py_ssize_t m = 0; m < n_sgl; m++) {
            Py_ssize_t d = (Py_ssize_t)sgl_dst[m];
            gt8[d] = (int8_t)((raw[sgl_src[m]] & ~1) | (d & 1));
        }
    }

    static inline int hapla_append_site_len(
        kstring_t *sbuf,
        const char *cname,
        size_t cname_len,
        int64_t pos1,
        const char *a0,
        size_t l0,
        const char *a1,
        size_t l1
    ) {
        char num[24];
        char *np = num + sizeof(num);
        uint64_t v = (uint64_t)pos1;
        while (v >= 100ULL) {
            uint64_t q = v / 100ULL;
            unsigned r = (unsigned)(v - q * 100ULL);
            np -= 2;
            memcpy(np, HAPLA_VCF_DIG2 + 2 * r, 2);
            v = q;
        }
        if (v >= 10ULL) {
            np -= 2;
            memcpy(np, HAPLA_VCF_DIG2 + 2 * (unsigned)v, 2);
        } else {
            *--np = (char)('0' + (unsigned)v);
        }
        size_t nlen = (size_t)((num + sizeof(num)) - np);
        size_t need = sbuf->l + cname_len + nlen + l0 + l1 + 4u;
        if (need > sbuf->m) {
            size_t ncap = sbuf->m ? sbuf->m * 2u : 65536u;
            while (ncap < need) ncap *= 2u;
            if (ks_resize(sbuf, ncap) < 0) return -1;
        }
        char *dst = sbuf->s + sbuf->l;
        memcpy(dst, cname, cname_len);
        dst += cname_len;
        *dst++ = '\t';
        memcpy(dst, np, nlen);
        dst += nlen;
        *dst++ = '\t';
        if (l0 == 1u) {
            *dst++ = a0[0];
        } else {
            memcpy(dst, a0, l0);
            dst += l0;
        }
        *dst++ = '\t';
        if (l1 == 1u) {
            *dst++ = a1[0];
        } else {
            memcpy(dst, a1, l1);
            dst += l1;
        }
        *dst++ = '\n';
        sbuf->l = need;
        return 0;
    }

    static inline int hapla_append_site(
        kstring_t *sbuf,
        const char *cname,
        size_t cname_len,
        int64_t pos1,
        const char *a0,
        const char *a1
    ) {
        size_t l0 = (a0[0] != '\0' && a0[1] == '\0') ? 1u : strlen(a0);
        size_t l1 = (a1[0] != '\0' && a1[1] == '\0') ? 1u : strlen(a1);
        return hapla_append_site_len(sbuf, cname, cname_len, pos1, a0, l0, a1, l1);
    }

    typedef struct {
        int32_t cached_rid;
        const char *cname;
        size_t cname_len;
        char fmt_buf[64];
        size_t fmt_len;
        int fmt_gt_only;
        int fmt_n;
        uint8_t fmt_types[32];
        char info_tags[16][64];
        size_t info_lens[16];
        int info_n;
    } hapla_vcf_cache_t;

    #if HAPLA_AVX2
    HAPLA_TARGET_AVX2
    static Py_ssize_t hapla_vcf_gt_only_avx2(
        const char **io_p,
        const char *end,
        uint8_t *__restrict out,
        Py_ssize_t i,
        Py_ssize_t N
    ) {
        const char *p = *io_p;
        __m256i v_pat = _mm256_set1_epi32(0x09307C30);
        __m256i v_msk = _mm256_set1_epi32((int)0xFFFEFFFEu);
        __m256i v_one = _mm256_set1_epi8(1);
        __m256i v_shuf = _mm256_setr_epi8(
            0, 2, 4, 6, 8, 10, 12, 14, -1, -1, -1, -1, -1, -1, -1, -1,
            0, 2, 4, 6, 8, 10, 12, 14, -1, -1, -1, -1, -1, -1, -1, -1
        );
        while (i + 8 < N && (size_t)(end - p) >= 32) {
            __m256i v = _mm256_loadu_si256((const __m256i *)p);
            __m256i bad = _mm256_and_si256(_mm256_xor_si256(v, v_pat), v_msk);
            if (!_mm256_testz_si256(bad, bad)) break;
            __m256i sh = _mm256_shuffle_epi8(_mm256_and_si256(v, v_one), v_shuf);
            __m256i pk = _mm256_permute4x64_epi64(sh, 0xD8);
            _mm_storeu_si128((__m128i *)(out + 2 * i), _mm256_castsi256_si128(pk));
            p += 32;
            i += 8;
        }
        *io_p = p;
        return i;
    }
    #endif

    static inline int hapla_vcf_validate_fmt(
        const bcf_hdr_t *hdr, const char *s, size_t len, hapla_vcf_cache_t *cache
    ) {
        if (len == 2 && s[0] == 'G' && s[1] == 'T') {
            cache->fmt_buf[0] = 'G';
            cache->fmt_buf[1] = 'T';
            cache->fmt_len = 2;
            cache->fmt_gt_only = 1;
            cache->fmt_n = 1;
            cache->fmt_types[0] = BCF_HT_STR;
            return 1;
        }
        if (len < 4 || s[0] != 'G' || s[1] != 'T' || s[2] != ':' || s[len - 1] == ':') return 0;
        if (len == cache->fmt_len && memcmp(s, cache->fmt_buf, len) == 0) return 1;
        if (len > sizeof(cache->fmt_buf)) return 0;
        int seen[32];
        uint8_t types[32];
        int gt_id = bcf_hdr_id2int(hdr, BCF_DT_ID, "GT");
        if (gt_id < 0 || !bcf_hdr_idinfo_exists(hdr, BCF_HL_FMT, gt_id)) return 0;
        seen[0] = gt_id;
        types[0] = BCF_HT_STR;
        int n_seen = 1;
        const char *p = s + 3;
        const char *end = s + len;
        while (p < end) {
            const char *colon = (const char *)memchr(p, ':', (size_t)(end - p));
            const char *te = colon ? colon : end;
            size_t tlen = (size_t)(te - p);
            if (tlen == 0 || tlen >= 64) return 0;
            char tag[64];
            memcpy(tag, p, tlen);
            tag[tlen] = '\0';
            int fid = bcf_hdr_id2int(hdr, BCF_DT_ID, tag);
            if (fid < 0 || !bcf_hdr_idinfo_exists(hdr, BCF_HL_FMT, fid)) return 0;
            for (int k = 0; k < n_seen; k++) {
                if (seen[k] == fid) return 0;
            }
            if (n_seen >= 32) return 0;
            seen[n_seen] = fid;
            types[n_seen] = (uint8_t)bcf_hdr_id2type(hdr, BCF_HL_FMT, fid);
            n_seen++;
            p = colon ? (colon + 1) : end;
        }
        memcpy(cache->fmt_buf, s, len);
        cache->fmt_len = len;
        cache->fmt_gt_only = 0;
        cache->fmt_n = n_seen;
        memcpy(cache->fmt_types, types, (size_t)n_seen);
        return 1;
    }

    static inline int hapla_vcf_validate_info(
        const bcf_hdr_t *hdr, const char *s, size_t len, hapla_vcf_cache_t *cache
    ) {
        if (len == 1 && s[0] == '.') return 1;
        const char *p = s;
        const char *end = s + len;
        while (p < end) {
            const char *semi = (const char *)memchr(p, ';', (size_t)(end - p));
            const char *ee = semi ? semi : end;
            if (ee == p) return 0;
            const char *eq = (const char *)memchr(p, '=', (size_t)(ee - p));
            const char *ke = eq ? eq : ee;
            size_t klen = (size_t)(ke - p);
            if (klen == 0 || klen >= 64) return 0;
            for (const char *q = p; q < ee; q++) {
                if ((unsigned char)*q < 0x20u) return 0;
            }
            int hit = 0;
            for (int i = 0; i < cache->info_n; i++) {
                if (cache->info_lens[i] == klen && memcmp(cache->info_tags[i], p, klen) == 0) {
                    hit = 1;
                    break;
                }
            }
            if (!hit) {
                char key[64];
                memcpy(key, p, klen);
                key[klen] = '\0';
                int iid = bcf_hdr_id2int(hdr, BCF_DT_ID, key);
                if (iid < 0 || !bcf_hdr_idinfo_exists(hdr, BCF_HL_INFO, iid)) return 0;
                if (cache->info_n < 16) {
                    memcpy(cache->info_tags[cache->info_n], p, klen);
                    cache->info_lens[cache->info_n] = klen;
                    cache->info_n++;
                }
            }
            p = semi ? (semi + 1) : end;
        }
        return 1;
    }

    static inline int hapla_vcf_skip_subfields(
        const char **io_p, const char *end, const hapla_vcf_cache_t *cache
    ) {
        const char *p = *io_p;
        int f = 1;
        while (p < end && *p == ':') {
            if (f >= cache->fmt_n) return 0;
            p++;
            const char *s = p;
            while (p < end && *p != ':' && *p != '\t') p++;
            if (p == s) return 0;
            uint8_t ht = cache->fmt_types[f];
            if (ht == BCF_HT_INT) {
                const char *q = s;
                while (q < p) {
                    const char *t0 = q;
                    if (*q == '.') {
                        q++;
                    } else {
                        if (*q == '-') q++;
                        const char *d0 = q;
                        while (q < p && (unsigned char)(*q - '0') <= 9u) q++;
                        if (q == d0 || (size_t)(q - d0) > 9u) return 0;
                    }
                    if (q < p) {
                        if (*q != ',' || q + 1 == p) return 0;
                        q++;
                    } else if (q == t0) {
                        return 0;
                    }
                }
            } else if (ht == BCF_HT_REAL) {
                const char *q = s;
                while (q < p) {
                    if (*q == '.' && (q + 1 == p || q[1] == ',')) {
                        q++;
                    } else {
                        if (*q == '-' || *q == '+') q++;
                        int has_dig = 0;
                        while (q < p && (unsigned char)(*q - '0') <= 9u) { has_dig = 1; q++; }
                        if (q < p && *q == '.') {
                            q++;
                            while (q < p && (unsigned char)(*q - '0') <= 9u) { has_dig = 1; q++; }
                        }
                        if (!has_dig) return 0;
                        if (q < p && (*q == 'e' || *q == 'E')) {
                            q++;
                            if (q < p && (*q == '-' || *q == '+')) q++;
                            const char *e0 = q;
                            while (q < p && (unsigned char)(*q - '0') <= 9u) q++;
                            if (q == e0) return 0;
                        }
                    }
                    if (q < p) {
                        if (*q != ',' || q + 1 == p) return 0;
                        q++;
                    }
                }
            } else {
                for (const char *q = s; q < p; q++) {
                    if ((unsigned char)*q < 0x20u) return 0;
                }
            }
            f++;
        }
        *io_p = p;
        return 1;
    }

    // Returns: 1 decoded fast, 0 fallback to vcf_parse, -1 OOM on site buffer
    static int hapla_parse_vcf_fast(
        const kstring_t *line,
        const bcf_hdr_t *hdr,
        int N,
        int32_t prev_rid,
        int64_t prev_pos,
        int save_sites,
        int use_avx2,
        hapla_vcf_cache_t *cache,
        uint8_t *__restrict out,
        int64_t *out_pos1,
        int32_t *out_rid,
        uint8_t *out_missing,
        kstring_t *sbuf
    ) {
        if (line->l < 16 || line->s == NULL || line->s[0] == '#') {
            return 0;
        }
        const char *p = line->s;
        const char *end = p + line->l;

        // 0: CHROM
        const char *t = (const char *)memchr(p, '\t', (size_t)(end - p));
        if (!t || t == p) return 0;
        size_t clen = (size_t)(t - p);
        int32_t rid = cache->cached_rid;
        if (rid < 0 || clen != cache->cname_len || memcmp(p, cache->cname, clen) != 0) {
            if (clen >= 256) return 0;
            char ctmp[256];
            memcpy(ctmp, p, clen);
            ctmp[clen] = '\0';
            rid = bcf_hdr_id2int(hdr, BCF_DT_CTG, ctmp);
            if (rid < 0 || rid >= hdr->n[BCF_DT_CTG]) return 0;
            const char *cn = bcf_hdr_id2name(hdr, rid);
            if (!cn || strlen(cn) != clen) return 0;
            cache->cached_rid = rid;
            cache->cname = cn;
            cache->cname_len = clen;
        }
        p = t + 1;

        // 1: POS
        t = (const char *)memchr(p, '\t', (size_t)(end - p));
        if (!t || t == p || (size_t)(t - p) > 15) return 0;
        int64_t pos1 = 0;
        for (const char *q = p; q < t; q++) {
            unsigned char d = (unsigned char)(*q - '0');
            if (d > 9u) return 0;
            pos1 = pos1 * 10 + (int64_t)d;
        }
        if (pos1 < 1) return 0;
        int64_t pos0 = pos1 - 1;
        if (rid < prev_rid || (rid == prev_rid && pos0 < prev_pos)) return 0;
        p = t + 1;

        // 2: ID
        t = (const char *)memchr(p, '\t', (size_t)(end - p));
        if (!t || t == p) return 0;
        p = t + 1;

        // 3: REF
        t = (const char *)memchr(p, '\t', (size_t)(end - p));
        if (!t || t == p) return 0;
        const char *ref_p = p;
        size_t ref_len = (size_t)(t - p);
        if (ref_len == 1) {
            char rc = ref_p[0];
            if (rc == '.' || rc == ',' || rc <= ' ') return 0;
        } else {
            for (size_t k = 0; k < ref_len; k++) {
                if (ref_p[k] == ',' || (unsigned char)ref_p[k] <= ' ') return 0;
            }
        }
        p = t + 1;

        // 4: ALT (must be biallelic: non-empty, not '.', no ',')
        t = (const char *)memchr(p, '\t', (size_t)(end - p));
        if (!t || t == p) return 0;
        const char *alt_p = p;
        size_t alt_len = (size_t)(t - p);
        if (alt_len == 1) {
            char ac = alt_p[0];
            if (ac == '.' || ac == ',' || ac <= ' ') return 0;
        } else {
            for (size_t k = 0; k < alt_len; k++) {
                if (alt_p[k] == ',' || (unsigned char)alt_p[k] <= ' ') return 0;
            }
        }
        p = t + 1;

        // 5: QUAL, 6: FILTER, 7: INFO
        t = (const char *)memchr(p, '\t', (size_t)(end - p));
        if (!t || t == p) return 0;
        p = t + 1;
        t = (const char *)memchr(p, '\t', (size_t)(end - p));
        if (!t || t == p) return 0;
        size_t flt_len = (size_t)(t - p);
        if (!((flt_len == 1 && p[0] == '.') || (flt_len == 4 && memcmp(p, "PASS", 4) == 0))) {
            return 0;
        }
        p = t + 1;
        t = (const char *)memchr(p, '\t', (size_t)(end - p));
        if (!t || t == p) return 0;
        if (!hapla_vcf_validate_info(hdr, p, (size_t)(t - p), cache)) return 0;
        p = t + 1;
        t = (const char *)memchr(p, '\t', (size_t)(end - p));
        if (!t || t == p) return 0;
        if (!hapla_vcf_validate_fmt(hdr, p, (size_t)(t - p), cache)) return 0;
        int gt_only = cache->fmt_gt_only;
        p = t + 1;

        // 9..9+N-1: sample genotypes
        Py_ssize_t i = 0;
        uint8_t absent = 0;
        #if HAPLA_NEON
        uint8x16_t v_0 = vdupq_n_u8('0');
        uint8x16_t v_2 = vdupq_n_u8(2);
        uint8x16_t v_bar = vdupq_n_u8('|');
        uint8x16_t v_tab = vdupq_n_u8('\t');
        #elif HAPLA_SSE2
        __m128i s_pat = _mm_set1_epi32(0x09307C30);
        __m128i s_msk = _mm_set1_epi32((int)0xFFFEFFFEu);
        __m128i s_zero = _mm_setzero_si128();
        __m128i s_one16 = _mm_set1_epi16(1);
        #endif
        while (i < N) {
            if (gt_only) {
                #if HAPLA_AVX2
                if (use_avx2 && i + 8 < N && (size_t)(end - p) >= 32) {
                    i = hapla_vcf_gt_only_avx2(&p, end, out, i, N);
                    if (i >= N) break;
                }
                #else
                (void)use_avx2;
                #endif
                #if HAPLA_NEON
                while (i + 16 < N && (size_t)(end - p) >= 64) {
                    uint8x16x4_t g = vld4q_u8((const uint8_t *)p);
                    uint8x16_t a0 = vsubq_u8(g.val[0], v_0);
                    uint8x16_t a1 = vsubq_u8(g.val[2], v_0);
                    uint8x16_t ok = vandq_u8(
                        vandq_u8(vcltq_u8(a0, v_2), vcltq_u8(a1, v_2)),
                        vandq_u8(vceqq_u8(g.val[1], v_bar), vceqq_u8(g.val[3], v_tab))
                    );
                    if (vminvq_u8(ok) != 0xFFu) break;
                    uint8x16x2_t pair;
                    pair.val[0] = a0;
                    pair.val[1] = a1;
                    vst2q_u8(out + 2 * i, pair);
                    p += 64;
                    i += 16;
                }
                #elif HAPLA_SSE2
                if (!use_avx2) {
                    while (i + 4 < N && (size_t)(end - p) >= 16) {
                        __m128i v = _mm_loadu_si128((const __m128i *)p);
                        __m128i bad = _mm_and_si128(_mm_xor_si128(v, s_pat), s_msk);
                        if (_mm_movemask_epi8(_mm_cmpeq_epi8(bad, s_zero)) != 0xFFFF) break;
                        __m128i lo16 = _mm_and_si128(v, s_one16);
                        _mm_storel_epi64((__m128i *)(out + 2 * i), _mm_packus_epi16(lo16, lo16));
                        p += 16;
                        i += 4;
                    }
                }
                #endif
            }
            if ((size_t)(end - p) < 3u) return 0;
            char c0 = p[0], sep = p[1], c1 = p[2];
            if (sep != '|' && sep != '/') return 0;
            uint8_t a0, a1;
            if (c0 == '0') a0 = 0;
            else if (c0 == '1') a0 = 1;
            else if (c0 == '.') a0 = 255;
            else return 0;
            if (c1 == '0') a1 = 0;
            else if (c1 == '1') a1 = 1;
            else if (c1 == '.') a1 = 255;
            else return 0;
            if (sep == '/' && a0 != a1) return 0;
            absent |= (uint8_t)((a0 == 255u) | (a1 == 255u));
            out[2 * i] = a0;
            out[2 * i + 1] = a1;
            p += 3;
            if (!gt_only && p < end && *p == ':') {
                if (!hapla_vcf_skip_subfields(&p, end, cache)) return 0;
            }
            if (i + 1 < N) {
                if (p >= end || *p != '\t') return 0;
                p++;
            } else {
                if (p != end) return 0;
            }
            i++;
        }
        if (save_sites) {
            if (hapla_append_site_len(
                sbuf, cache->cname, cache->cname_len, pos1, ref_p, ref_len, alt_p, alt_len
            ) < 0) {
                return -1;
            }
        }
        *out_pos1 = pos1;
        *out_rid = rid;
        *out_missing = absent != 0;
        return 1;
    }
    """
    ctypedef struct hapla_vcf_cache_t:
        int32_t cached_rid
        const char* cname
        size_t cname_len
        char fmt_buf[64]
        size_t fmt_len
        int fmt_gt_only
        int fmt_n
        uint8_t fmt_types[32]
        char info_tags[16][64]
        size_t info_lens[16]
        int info_n
    int hapla_hts_is_vcf(htsFile*) noexcept nogil
    int hapla_hts_read_line(htsFile*, kstring_t*) noexcept nogil
    int hapla_bcf_first_gt8(const bcf1_t*, int, Py_ssize_t, const int8_t**) noexcept nogil
    int hapla_bcf_ref_alt(
        const bcf1_t*, const char**, size_t*, const char**, size_t*
    ) noexcept nogil
    int hapla_parse_vcf_fast(
        const kstring_t*, const bcf_hdr_t*, int, int32_t, int64_t, int, int,
        hapla_vcf_cache_t*, uint8_t*, int64_t*, int32_t*, uint8_t*, kstring_t*
    ) noexcept nogil
    int hapla_decode8(const int8_t*, uint8_t*, int, uint8_t*, int) noexcept nogil
    int hapla_append_site_len(
        kstring_t*, const char*, size_t, int64_t, const char*, size_t, const char*, size_t
    ) noexcept nogil
    int hapla_append_site(kstring_t*, const char*, size_t, int64_t, const char*, const char*) noexcept nogil
    int hapla_validate_gt8(const int8_t*, Py_ssize_t, int) noexcept nogil
    int hapla_bcf_init_gt8(kstring_t*, int, Py_ssize_t, int8_t**) noexcept nogil
    int hapla_bcf_write_gt8(htsFile*, bcf_hdr_t*, bcf1_t*, const kstring_t*, uint32_t) noexcept nogil
    int hapla_read_path_file(const char*, int16_t*, Py_ssize_t, Py_ssize_t, int, int, int) noexcept nogil
    int hapla_apply_support_file(
        const char*, int16_t*, Py_ssize_t, Py_ssize_t, double, int, int
    ) noexcept nogil
    void hapla_filter_homozygous(int16_t*, Py_ssize_t, Py_ssize_t, int, int) noexcept nogil
    void hapla_filter_tracts(
        int16_t*, Py_ssize_t, Py_ssize_t, Py_ssize_t, const int64_t*, Py_ssize_t,
        const int64_t*, const int64_t*, int64_t, int, int
    ) noexcept nogil
    int hapla_write_path_file(const char*, const int16_t*, Py_ssize_t, Py_ssize_t, int) noexcept nogil
    void hapla_deconv_weights(
        const int16_t*, const int64_t*, int64_t*, Py_ssize_t, Py_ssize_t, Py_ssize_t, int, int
    ) noexcept nogil
    void hapla_expand_deconv_map(
        const uint8_t*, const int16_t*, const int32_t*, uint8_t*,
        Py_ssize_t, Py_ssize_t, Py_ssize_t, Py_ssize_t, Py_ssize_t,
        Py_ssize_t, Py_ssize_t, Py_ssize_t, Py_ssize_t, int, int, int
    ) noexcept nogil
    void hapla_reset_gt8_u16(
        int8_t*, const uint16_t*, Py_ssize_t, const uint16_t*, Py_ssize_t
    ) noexcept nogil
    void hapla_reset_gt8_i32(
        int8_t*, const int32_t*, Py_ssize_t, const int32_t*, Py_ssize_t
    ) noexcept nogil
    void hapla_scatter_gt8_u16(
        const int8_t*, int8_t*, const uint16_t*, const uint16_t*, Py_ssize_t,
        const uint16_t*, const uint16_t*, Py_ssize_t
    ) noexcept nogil
    void hapla_scatter_gt8_i32(
        const int8_t*, int8_t*, const int32_t*, const int32_t*, Py_ssize_t,
        const int32_t*, const int32_t*, Py_ssize_t
    ) noexcept nogil
    void hapla_scatter_gt32_u16(
        const int32_t*, int8_t*, const uint16_t*, const uint16_t*, Py_ssize_t,
        const uint16_t*, const uint16_t*, Py_ssize_t
    ) noexcept nogil
    void hapla_scatter_gt32_i32(
        const int32_t*, int8_t*, const int32_t*, const int32_t*, Py_ssize_t,
        const int32_t*, const int32_t*, Py_ssize_t
    ) noexcept nogil


### Decode phased INT8 GT and diagnose invalid rows with auto-vectorizable C loop
cdef inline bint decode8(
    const int8_t* raw,
    uint8_t* output,
    int samples,
    uint8_t* missing,
    int use_avx2,
) noexcept nogil:
    return hapla_decode8(raw, output, samples, missing, use_avx2) != 0


### Read and validate a (2*N, W) integer ancestry path file directly in C
def readPathFile(path, Py_ssize_t H, Py_ssize_t W, int K, int threads = 1, bint omp = True):
    cdef:
        bytes encoded = os.fsencode(path)
        const char* c_path = encoded
        int16_t[:, ::1] out
        int status
    if H < 1 or W < 1 or K < 1 or K > 32767:
        raise ValueError(f"Invalid matrix dimensions: {path}")
    out = np.empty((H, W), dtype=np.int16)
    with nogil:
        status = hapla_read_path_file(c_path, &out[0, 0], H, W, K, threads, 1 if omp else 0)
    if status == 1:
        raise OSError(f"Cannot read ancestry path file: {path}")
    if status == 2:
        raise ValueError(f"Invalid matrix dimensions: {path}")
    if status == 3:
        raise ValueError(f"Invalid ancestry path labels: {path}")
    if status == 4:
        raise MemoryError("Cannot allocate ancestry path read buffer")
    return np.asarray(out)


### Stream call-support floats in C and mask entries below threshold in place
def applySupportFile(
    path, int16_t[:, ::1] arr, double threshold, int threads = 1, bint omp = True
):
    cdef:
        bytes encoded = os.fsencode(path)
        const char* c_path = encoded
        Py_ssize_t H = arr.shape[0], W = arr.shape[1]
        int status
    if H < 1 or W < 1:
        raise ValueError(f"Invalid matrix dimensions: {path}")
    with nogil:
        status = hapla_apply_support_file(
            c_path, &arr[0, 0], H, W, threshold, threads, 1 if omp else 0
        )
    if status == 1:
        raise OSError(f"Cannot read call-support file: {path}")
    if status == 2:
        raise ValueError(f"Invalid matrix dimensions: {path}")
    if status == 3:
        raise ValueError(f"Invalid call-support matrix: {path}")
    if status == 4:
        raise MemoryError("Cannot allocate call-support read buffer")


### Mask heterozygous or missing ancestry pairs in place
def filterHomozygous(int16_t[:, ::1] arr, int threads = 1, bint omp = True):
    cdef Py_ssize_t H = arr.shape[0], W = arr.shape[1], N = H >> 1
    if H % 2:
        raise ValueError("Homozygous filtering requires diploid haplotype rows")
    if N == 0 or W == 0:
        return
    with nogil:
        hapla_filter_homozygous(&arr[0, 0], N, W, threads, 1 if omp else 0)


### Mask ancestry tracts shorter than min_len windows or spanning fewer than min_bp base pairs
### (first window start to last window end) within chromosome segments in place
def filterTracts(
    int16_t[:, ::1] arr,
    Py_ssize_t min_len,
    breaks=(),
    bounds=None,
    int64_t min_bp=0,
    int threads=1,
    bint omp=True,
):
    cdef:
        Py_ssize_t H = arr.shape[0], W = arr.shape[1]
        object brk_obj = np.ascontiguousarray(breaks, dtype=np.int64)
        const int64_t[::1] brk
        const int64_t[::1] beg
        const int64_t[::1] end
        Py_ssize_t nb
        const int64_t* brk_ptr
        const int64_t* beg_ptr = NULL
        const int64_t* end_ptr = NULL
    if min_bp > 0:
        if bounds is None:
            raise ValueError("Physical tract filtering requires window coordinates")
        beg = np.ascontiguousarray(bounds[0], dtype=np.int64)
        end = np.ascontiguousarray(bounds[1], dtype=np.int64)
        if beg.shape[0] != W or end.shape[0] != W:
            raise ValueError("Window coordinates must match the path width")
        if W > 0:
            beg_ptr, end_ptr = &beg[0], &end[0]
    if H == 0 or W == 0 or (min_len <= 1 and min_bp <= 0):
        return
    if brk_obj.ndim != 1:
        raise ValueError("Segment breaks must be one-dimensional")
    nb = brk_obj.shape[0]
    if nb > 1 and np.any(brk_obj[1:] < brk_obj[: nb - 1]):
        brk_obj = np.ascontiguousarray(np.sort(brk_obj), dtype=np.int64)
    brk = brk_obj
    brk_ptr = &brk[0] if nb > 0 else NULL
    with nogil:
        hapla_filter_tracts(
            &arr[0, 0], H, W, min_len, brk_ptr, nb, beg_ptr, end_ptr, min_bp,
            threads, 1 if omp else 0,
        )


### Write an int16 ancestry path matrix in exact space-separated integer format
def writePathFile(path, const int16_t[:, ::1] arr, int threads = 1):
    cdef:
        bytes encoded = os.fsencode(path)
        const char* c_path = encoded
        Py_ssize_t H = arr.shape[0], W = arr.shape[1]
        const int16_t* ptr = &arr[0, 0] if H > 0 and W > 0 else NULL
        int err
    with nogil:
        err = hapla_write_path_file(c_path, ptr, H, W, threads)
    if err == 2:
        raise MemoryError("Cannot allocate path output buffer")
    if err != 0:
        raise OSError(f"Cannot write ancestry path file: {path}")


### Count retained haplotypes once per sample and window
def deconvWeights(
    const int16_t[:, ::1] ancestry,
    const int64_t[::1] widths,
    int64_t[:, ::1] counts,
    int threads = 1,
    bint omp = True,
):
    cdef Py_ssize_t N = counts.shape[0], K = counts.shape[1], W = widths.shape[0]
    if ancestry.shape[0] != 2 * N or ancestry.shape[1] != W:
        raise ValueError("Ancestry paths and window widths differ")
    if N == 0 or W == 0 or K == 0:
        return
    with nogil:
        hapla_deconv_weights(
            &ancestry[0, 0], &widths[0], &counts[0, 0], N, W, K, threads, 1 if omp else 0
        )


### Build a direct (sample, ancestry) -> copy map, or NULL on duplicate or OOM
cdef int32_t* _buildCopyMap(
    const int32_t[:, ::1] selected, Py_ssize_t S, Py_ssize_t N, Py_ssize_t K_span
) noexcept nogil:
    cdef:
        int32_t* copy_of = <int32_t*>malloc(<size_t>(N * K_span) * sizeof(int32_t))
        Py_ssize_t j, i, k
    if copy_of == NULL:
        return NULL
    memset(copy_of, 0xFF, <size_t>(N * K_span) * sizeof(int32_t))
    for j in range(S):
        i = selected[j, 0]
        k = selected[j, 1]
        if copy_of[i * K_span + k] >= 0:
            free(copy_of)
            return NULL
        copy_of[i * K_span + k] = <int32_t>j
    return copy_of


### Build a reusable (N, K_span) int32 lookup map once per deconvolution run
def buildCopyMap(const int32_t[:, ::1] selected, Py_ssize_t N):
    cdef:
        Py_ssize_t S = selected.shape[0], j, i, k, max_k = -1, K_span
        int32_t[:, ::1] out
    if selected.shape[1] != 2 or N < 0:
        raise ValueError("Invalid selected-copy indices")
    if S == 0 or N == 0:
        return None
    for j in range(S):
        i = selected[j, 0]
        k = selected[j, 1]
        if i < 0 or i >= N or k < 0:
            raise ValueError("Invalid selected-copy indices")
        if k > max_k:
            max_k = k
    if max_k >= 256 or N * (max_k + 1) > 16 * 1024 * 1024:
        return None
    K_span = max_k + 1
    out = np.full((N, K_span), -1, dtype=np.int32)
    for j in range(S):
        i = selected[j, 0]
        k = selected[j, 1]
        if out[i, k] >= 0:
            return None
        out[i, k] = <int32_t>j
    return np.asarray(out)


### Fill one output block without materializing the expanded chromosome
def expandDeconv(
    const uint8_t[:, ::1] labels,
    const int16_t[:, ::1] ancestry,
    const int32_t[:, ::1] selected,
    uint8_t[:, ::1] out,
    Py_ssize_t beg,
    bint include_original = False,
    int threads = 1,
    const int32_t[:, ::1] copy_map = None,
    bint omp = True,
):
    cdef:
        Py_ssize_t N = labels.shape[1] // 2, W = labels.shape[0], S = selected.shape[0]
        Py_ssize_t w, j, i, k, off = 2 * N if include_original else 0
        Py_ssize_t out_stride = off + 2 * S
        Py_ssize_t lbl_stride = labels.shape[1], anc_stride = ancestry.shape[1]
        Py_ssize_t max_k = -1, K_span = 0
        int32_t* copy_of = NULL
        const int32_t* map_ptr = NULL
        bint use_map = False
        uint8_t* out_ptr
        const uint8_t* lbl_ptr
        const int16_t* anc_ptr
    if (
        labels.shape[1] % 2 or selected.shape[1] != 2 or ancestry.shape[0] != 2 * N or beg < 0
        or beg > anc_stride or W > anc_stride - beg or out.shape[0] != W
        or out.shape[1] != out_stride
    ):
        raise ValueError("Invalid deconvolution block dimensions")
    if copy_map is not None:
        if copy_map.shape[0] != N or copy_map.shape[1] < 1:
            raise ValueError("Invalid copy map dimensions")
        if S > 0 and N == 0:
            raise ValueError("Invalid selected-copy indices")
        K_span = copy_map.shape[1]
        if S > 0 and N > 0:
            map_ptr = &copy_map[0, 0]
            use_map = True
    else:
        for j in range(S):
            if selected[j, 0] < 0 or selected[j, 0] >= N or selected[j, 1] < 0:
                raise ValueError("Invalid selected-copy indices")
            if selected[j, 1] > max_k:
                max_k = selected[j, 1]
    if W == 0 or out_stride == 0:
        return

    out_ptr = &out[0, 0]
    lbl_ptr = &labels[0, 0] if lbl_stride > 0 else NULL
    anc_ptr = &ancestry[0, 0] if anc_stride > 0 and N > 0 else NULL

    if (
        not use_map
        and S > 0
        and max_k < 256
        and N > 0
        and N * (max_k + 1) <= 16 * 1024 * 1024
        and W * S > N * (max_k + 1)
    ):
        K_span = max_k + 1
        copy_of = _buildCopyMap(selected, S, N, K_span)
        if copy_of != NULL:
            map_ptr = copy_of
            use_map = True

    try:
        with nogil:
            if S == 0:
                if include_original and off > 0:
                    for w in range(W):
                        memcpy(out_ptr + w * out_stride, lbl_ptr + w * lbl_stride, <size_t>off)
            elif use_map:
                hapla_expand_deconv_map(
                    lbl_ptr, anc_ptr, map_ptr, out_ptr, N, W, S, beg, off,
                    lbl_stride, anc_stride, out_stride, K_span,
                    1 if include_original else 0, threads, 1 if omp else 0,
                )
            else:
                if include_original and off > 0:
                    for w in range(W):
                        memcpy(out_ptr + w * out_stride, lbl_ptr + w * lbl_stride, <size_t>off)
                for w in range(W):
                    for j in range(S):
                        i, k = 2 * selected[j, 0], selected[j, 1]
                        out[w, off + 2 * j] = (
                            labels[w, i] if ancestry[i, beg + w] == k else 255
                        )
                        out[w, off + 2 * j + 1] = (
                            labels[w, i + 1] if ancestry[i + 1, beg + w] == k else 255
                        )
    finally:
        if copy_of != NULL:
            free(copy_of)


### Share one HTSlib BGZF worker pool across concurrent BCF streams
cdef class BcfThreadPool:
    cdef:
        hts_tpool* pool
        Py_ssize_t active

    ### Initialize pool pointers
    def __cinit__(self):
        self.pool = NULL
        self.active = 0

    ### Allocate HTSlib thread pool
    def __init__(self, int threads):
        if self.pool != NULL:
            raise RuntimeError("HTSlib thread pool is already initialized")
        if threads < 1:
            raise ValueError("HTSlib thread pool size must be positive")
        self.pool = hts_tpool_init(threads)
        if self.pool == NULL:
            raise OSError("HTSlib could not initialize thread pool")

    ### Destroy idle HTSlib thread pool
    def close(self):
        if self.active > 0:
            raise RuntimeError("Cannot destroy HTSlib thread pool while streams are active")
        if self.pool != NULL:
            hts_tpool_destroy(self.pool)
            self.pool = NULL

    ### Release thread pool on garbage collection
    def __dealloc__(self):
        if self.pool != NULL and self.active == 0:
            hts_tpool_destroy(self.pool)
            self.pool = NULL

    ### Enter context manager
    def __enter__(self):
        return self

    ### Exit context manager and close pool
    def __exit__(self, *args):
        self.close()


### Stream masked ancestry copies directly to compressed BCF without VCF text
def writeDeconvBcf(
    path,
    out,
    const int16_t[:, ::1] ancestry,
    const int32_t[:, ::1] selected,
    widths,
    copy_ids,
    bint include_original = False,
    int threads = 0,
    samples = None,
    windows = None,
    BcfThreadPool pool = None,
    bint src_pool = True,
    const int32_t[:, ::1] copy_map = None,
):
    cdef:
        object width_obj = np.ascontiguousarray(widths, dtype=np.int64)
        const int64_t[::1] width = width_obj
        bytes src_name = os.fsencode(path), dst_name = os.fsencode(out), sample
        htsFile* src = NULL
        htsFile* dst = NULL
        htsThreadPool tpool
        bint owns_pool = False
        bint acquired_pool = False
        bcf_hdr_t* src_hdr = NULL
        bcf_hdr_t* dst_hdr = NULL
        bcf1_t* record = NULL
        bcf_fmt_t* fmt = NULL
        const int8_t* raw = NULL
        int32_t* src_gt = NULL
        int8_t* gt8 = NULL
        kstring_t gt_ks
        uint16_t* pair_src16 = NULL
        uint16_t* pair_dst16 = NULL
        uint16_t* sgl_src16 = NULL
        uint16_t* sgl_dst16 = NULL
        int32_t* pair_src32 = NULL
        int32_t* pair_dst32 = NULL
        int32_t* sgl_src32 = NULL
        int32_t* sgl_dst32 = NULL
        int32_t* copy_of = NULL
        const int32_t* map_ptr = NULL
        int16_t* anc_tile = NULL
        int cap = 0, status = 0, error = 0, eof_ok = 0, use_avx2 = hapla_has_avx2()
        Py_ssize_t N, W, S, out_n, off, i, j, n_pair = 0, n_sgl = 0, w = 0, seen = 0, records = 0
        Py_ssize_t max_k = -1, K_span = 0, tile_cap = 0, tile_w0 = -1, tile_len = 0, tw, h_row
        bint use_map = False, use_u16 = False, fast_gt = False
        int32_t a, b, k, gid, dst_gid, dst_j0, dst_j1
        int16_t a0, a1
        const int16_t* anc_ptr = NULL
        const int16_t* tile_row = NULL
        const int16_t* src_row = NULL
        const int64_t[:, ::1] bounds = None
        int32_t[::1] rids = None

    tpool.pool = NULL
    tpool.qsize = 0
    gt_ks.l = 0
    gt_ks.m = 0
    gt_ks.s = NULL

    if threads < 0:
        raise ValueError("HTSlib threads must be nonnegative")
    if ancestry.shape[0] % 2 or selected.shape[1] != 2:
        raise ValueError("Invalid ancestry paths or selected-copy indices")
    N, W, S = ancestry.shape[0] // 2, ancestry.shape[1], selected.shape[0]
    if not N or not W or len(width) != W or len(copy_ids) != S:
        raise ValueError("Deconvolution inputs have incompatible dimensions")
    if np.any(width_obj < 1):
        raise ValueError("Window sizes must be positive")
    for j in range(S):
        if selected[j, 0] < 0 or selected[j, 0] >= N or selected[j, 1] < 0:
            raise ValueError("Invalid selected-copy indices")
        if selected[j, 1] > max_k:
            max_k = selected[j, 1]
    off = N if include_original else 0
    out_n = off + S
    if not out_n or N > 16777215 or out_n > 16777215 or len(set(copy_ids)) != S:
        raise ValueError("Invalid output sample count or duplicate sample IDs")
    if windows is not None and len(windows) != W:
        raise ValueError("Window coordinates do not match ancestry paths")
    if copy_map is not None:
        if copy_map.shape[0] != N or copy_map.shape[1] < 1:
            raise ValueError("Invalid copy map dimensions")
    anc_ptr = &ancestry[0, 0]
    use_u16 = (2 * out_n <= 65535 and 2 * N <= 65535)
    try:
        if pool is not None:
            if pool.pool == NULL:
                raise ValueError("HTSlib thread pool is closed")
            tpool.pool = pool.pool
            pool.active += 1
            acquired_pool = True
        elif threads > 0:
            tpool.pool = hts_tpool_init(threads)
            if tpool.pool == NULL:
                raise OSError("HTSlib could not initialize thread pool")
            owns_pool = True
        src = hts_open(src_name, b"r")
        if src == NULL:
            raise OSError(f"Cannot open genotype file: {path}")
        eof_ok = hts_check_EOF(src)
        if eof_ok == 0:
            raise ValueError(f"Truncated BGZF/BCF file (missing EOF marker): {path}")
        if eof_ok < 0:
            raise OSError(f"Cannot verify EOF of genotype file: {path}")
        if tpool.pool != NULL and src_pool and hts_set_opt(src, HTS_OPT_THREAD_POOL, &tpool) != 0:
            raise OSError("HTSlib could not attach decompression thread pool")
        src_hdr = bcf_hdr_read(src)
        if src_hdr == NULL or bcf_hdr_nsamples(src_hdr) != N:
            raise ValueError("Genotype samples do not match ancestry paths")
        if samples is not None and list(samples) != [
            src_hdr.samples[i].decode("utf-8") for i in range(N)
        ]:
            raise ValueError("Genotype sample order differs from cluster samples")
        if windows is not None:
            bounds = np.ascontiguousarray([(r[1], r[2]) for r in windows], dtype=np.int64)
            rids = np.empty(W, np.int32)
            for w in range(W):
                sample = os.fsencode(windows[w][0])
                rids[w] = bcf_hdr_id2int(src_hdr, BCF_DT_CTG, sample)
                if rids[w] < 0:
                    raise ValueError("Genotype contigs differ from cluster windows")
        w = 0
        gid = bcf_hdr_id2int(src_hdr, BCF_DT_ID, b"GT")
        if gid < 0 or not bcf_hdr_idinfo_exists(src_hdr, BCF_HL_FMT, gid):
            raise ValueError(f"VCF/BCF header does not declare FORMAT/GT: {path}")
        dst_hdr = (
            bcf_hdr_dup(src_hdr)
            if include_original
            else bcf_hdr_subset(src_hdr, 0, NULL, NULL)
        )
        if dst_hdr == NULL:
            raise MemoryError("Cannot allocate output BCF header")
        bcf_hdr_remove(dst_hdr, BCF_HL_FMT, NULL)
        if bcf_hdr_append(
            dst_hdr, b"##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Phased genotypes\">"
        ) != 0:
            raise MemoryError("Cannot define output GT format")
        for name in copy_ids:
            sample = os.fsencode(name)
            if bcf_hdr_add_sample(dst_hdr, sample) != 0:
                raise ValueError(f"Cannot add output sample: {name}")
        if bcf_hdr_sync(dst_hdr) != 0:
            raise ValueError("Cannot finalize output BCF header")
        if bcf_hdr_nsamples(dst_hdr) != out_n:
            raise ValueError("Output BCF sample count is invalid")
        dst_gid = bcf_hdr_id2int(dst_hdr, BCF_DT_ID, b"GT")
        if dst_gid < 0:
            raise ValueError("Cannot locate output GT format ID")
        dst = hts_open(dst_name, b"wb")
        if dst == NULL:
            raise OSError(f"Cannot create BCF output: {out}")
        if tpool.pool != NULL and hts_set_opt(dst, HTS_OPT_THREAD_POOL, &tpool) != 0:
            raise OSError("HTSlib could not attach compression thread pool")
        if bcf_hdr_write(dst, dst_hdr) != 0:
            raise OSError("Cannot write BCF header")
        record = bcf_init()
        if use_u16:
            pair_src16 = <uint16_t*>malloc(
                <size_t>max(<Py_ssize_t>1, max(S, N) if copy_map is not None else S) * sizeof(uint16_t)
            )
            pair_dst16 = <uint16_t*>malloc(
                <size_t>max(<Py_ssize_t>1, max(S, N) if copy_map is not None else S) * sizeof(uint16_t)
            )
            sgl_src16 = <uint16_t*>malloc(
                <size_t>max(<Py_ssize_t>1, 2 * (max(S, N) if copy_map is not None else S))
                * sizeof(uint16_t)
            )
            sgl_dst16 = <uint16_t*>malloc(
                <size_t>max(<Py_ssize_t>1, 2 * (max(S, N) if copy_map is not None else S))
                * sizeof(uint16_t)
            )
        else:
            pair_src32 = <int32_t*>malloc(
                <size_t>max(<Py_ssize_t>1, max(S, N) if copy_map is not None else S) * sizeof(int32_t)
            )
            pair_dst32 = <int32_t*>malloc(
                <size_t>max(<Py_ssize_t>1, max(S, N) if copy_map is not None else S) * sizeof(int32_t)
            )
            sgl_src32 = <int32_t*>malloc(
                <size_t>max(<Py_ssize_t>1, 2 * (max(S, N) if copy_map is not None else S))
                * sizeof(int32_t)
            )
            sgl_dst32 = <int32_t*>malloc(
                <size_t>max(<Py_ssize_t>1, 2 * (max(S, N) if copy_map is not None else S))
                * sizeof(int32_t)
            )
        if (
            record == NULL
            or (
                use_u16 and (
                    pair_src16 == NULL or pair_dst16 == NULL
                    or sgl_src16 == NULL or sgl_dst16 == NULL
                )
            )
            or (
                not use_u16 and (
                    pair_src32 == NULL or pair_dst32 == NULL
                    or sgl_src32 == NULL or sgl_dst32 == NULL
                )
            )
            or hapla_bcf_init_gt8(&gt_ks, dst_gid, out_n, &gt8) != 0
        ):
            raise MemoryError("Cannot allocate BCF deconvolution buffers")
        if S > 0:
            if copy_map is not None:
                K_span = copy_map.shape[1]
                map_ptr = &copy_map[0, 0]
            elif max_k < 256 and N * (max_k + 1) <= 16 * 1024 * 1024:
                K_span = max_k + 1
                copy_of = _buildCopyMap(selected, S, N, K_span)
                map_ptr = copy_of
            if map_ptr != NULL:
                tile_cap = min(<Py_ssize_t>64, max(<Py_ssize_t>1, (2 * 1024 * 1024) // (4 * N)))
                anc_tile = <int16_t*>malloc(<size_t>(tile_cap * 2 * N) * sizeof(int16_t))
        use_map = map_ptr != NULL and anc_tile != NULL
        with nogil:
            # Initialize ancestry-copy slots once to phased missing (0, 1) = .|.
            for j in range(S):
                gt8[2 * (off + j)] = 0
                gt8[2 * (off + j) + 1] = 1

            while True:
                status = bcf_read(src, src_hdr, record)
                if status == -1:
                    break
                if status < -1 or record.errcode:
                    error = 1
                    break
                if w >= W:
                    error = 3
                    break
                if record.n_allele != 2:
                    error = 7
                    break
                if record.n_sample != <uint32_t>N:
                    error = 2
                    break
                if windows is not None and (
                    record.rid != rids[w] or record.pos + 1 < bounds[w, 0]
                    or record.pos + 1 > bounds[w, 1]
                    or (seen == 0 and record.pos + 1 != bounds[w, 0])
                    or (seen + 1 == width[w] and record.pos + 1 != bounds[w, 1])
                ):
                    error = 8
                    break

                # Rebuild the window-local active scatter list once per window
                if seen == 0:
                    if use_u16:
                        hapla_reset_gt8_u16(gt8, pair_dst16, n_pair, sgl_dst16, n_sgl)
                    else:
                        hapla_reset_gt8_i32(gt8, pair_dst32, n_pair, sgl_dst32, n_sgl)
                    n_pair = 0
                    n_sgl = 0
                    if use_map:
                        if tile_w0 < 0 or w >= tile_w0 + tile_len:
                            tile_w0 = w
                            tile_len = min(tile_cap, W - w)
                            for h_row in range(2 * N):
                                src_row = anc_ptr + h_row * W + tile_w0
                                for tw in range(tile_len):
                                    anc_tile[tw * (2 * N) + h_row] = src_row[tw]
                        tile_row = anc_tile + (w - tile_w0) * (2 * N)
                        for i in range(N):
                            a0 = tile_row[2 * i]
                            a1 = tile_row[2 * i + 1]
                            dst_j0 = map_ptr[i * K_span + a0] if 0 <= a0 < K_span else -1
                            dst_j1 = map_ptr[i * K_span + a1] if 0 <= a1 < K_span else -1
                            if dst_j0 >= 0 and dst_j0 < S and dst_j0 == dst_j1:
                                if use_u16:
                                    pair_src16[n_pair] = <uint16_t>i
                                    pair_dst16[n_pair] = <uint16_t>(off + dst_j0)
                                else:
                                    pair_src32[n_pair] = <int32_t>i
                                    pair_dst32[n_pair] = <int32_t>(off + dst_j0)
                                n_pair += 1
                            else:
                                if dst_j0 >= 0 and dst_j0 < S:
                                    if use_u16:
                                        sgl_src16[n_sgl] = <uint16_t>(2 * i)
                                        sgl_dst16[n_sgl] = <uint16_t>(2 * (off + dst_j0))
                                    else:
                                        sgl_src32[n_sgl] = <int32_t>(2 * i)
                                        sgl_dst32[n_sgl] = <int32_t>(2 * (off + dst_j0))
                                    n_sgl += 1
                                if dst_j1 >= 0 and dst_j1 < S:
                                    if use_u16:
                                        sgl_src16[n_sgl] = <uint16_t>(2 * i + 1)
                                        sgl_dst16[n_sgl] = <uint16_t>(2 * (off + dst_j1) + 1)
                                    else:
                                        sgl_src32[n_sgl] = <int32_t>(2 * i + 1)
                                        sgl_dst32[n_sgl] = <int32_t>(2 * (off + dst_j1) + 1)
                                    n_sgl += 1
                    else:
                        for j in range(S):
                            i = selected[j, 0]
                            k = selected[j, 1]
                            if ancestry[2 * i, w] == k and ancestry[2 * i + 1, w] == k:
                                if use_u16:
                                    pair_src16[n_pair] = <uint16_t>i
                                    pair_dst16[n_pair] = <uint16_t>(off + j)
                                else:
                                    pair_src32[n_pair] = <int32_t>i
                                    pair_dst32[n_pair] = <int32_t>(off + j)
                                n_pair += 1
                            else:
                                if ancestry[2 * i, w] == k:
                                    if use_u16:
                                        sgl_src16[n_sgl] = <uint16_t>(2 * i)
                                        sgl_dst16[n_sgl] = <uint16_t>(2 * (off + j))
                                    else:
                                        sgl_src32[n_sgl] = <int32_t>(2 * i)
                                        sgl_dst32[n_sgl] = <int32_t>(2 * (off + j))
                                    n_sgl += 1
                                if ancestry[2 * i + 1, w] == k:
                                    if use_u16:
                                        sgl_src16[n_sgl] = <uint16_t>(2 * i + 1)
                                        sgl_dst16[n_sgl] = <uint16_t>(2 * (off + j) + 1)
                                    else:
                                        sgl_src32[n_sgl] = <int32_t>(2 * i + 1)
                                        sgl_dst32[n_sgl] = <int32_t>(2 * (off + j) + 1)
                                    n_sgl += 1

                fast_gt = hapla_bcf_first_gt8(record, gid, N, &raw) != 0
                if not fast_gt:
                    fmt = bcf_get_fmt_id(record, gid)
                    if fmt == NULL or fmt.n != 2:
                        error = 2
                        break
                    if (
                        fmt.type == BCF_BT_INT8
                        and fmt.size == 2
                        and <uint32_t>fmt.p_len >= <uint32_t>(2 * N)
                    ):
                        raw = <const int8_t*>fmt.p
                        fast_gt = True
                if fast_gt:
                    if not hapla_validate_gt8(raw, N, use_avx2):
                        error = 9
                        break
                    if include_original:
                        memcpy(gt8, raw, <size_t>(2 * N))
                    if use_u16:
                        hapla_scatter_gt8_u16(
                            raw, gt8, pair_src16, pair_dst16, n_pair, sgl_src16, sgl_dst16, n_sgl
                        )
                    else:
                        hapla_scatter_gt8_i32(
                            raw, gt8, pair_src32, pair_dst32, n_pair, sgl_src32, sgl_dst32, n_sgl
                        )
                else:
                    status = bcf_get_genotypes(src_hdr, record, &src_gt, &cap)
                    if status != 2 * N:
                        error = 2
                        break
                    for i in range(N):
                        a, b = src_gt[2 * i], src_gt[2 * i + 1]
                        if (
                            a < 0 or b < 0 or a > 5 or b > 5
                            or ((a >> 1) != (b >> 1) and not (b & 1))
                        ):
                            error = 9
                            break
                    if error:
                        break
                    if include_original:
                        for i in range(2 * N):
                            gt8[i] = <int8_t>src_gt[i]
                    if use_u16:
                        hapla_scatter_gt32_u16(
                            src_gt, gt8, pair_src16, pair_dst16, n_pair,
                            sgl_src16, sgl_dst16, n_sgl,
                        )
                    else:
                        hapla_scatter_gt32_i32(
                            src_gt, gt8, pair_src32, pair_dst32, n_pair,
                            sgl_src32, sgl_dst32, n_sgl,
                        )

                if hapla_bcf_write_gt8(dst, dst_hdr, record, &gt_ks, <uint32_t>out_n) != 0:
                    error = 6
                    break
                records += 1
                seen += 1
                if seen == width[w]:
                    seen = 0
                    w += 1
        if error == 6:
            raise OSError(f"Cannot write BCF record: {out}")
        if error or w != W or seen:
            reason = {
                1: "Malformed or truncated BCF record",
                2: "Only diploid GT is supported",
                3: "Genotype input has more variants than cluster windows",
                7: "Only biallelic variants are supported",
                8: "Genotype coordinates differ from cluster windows",
                9: "Only phased diploid biallelic GT is supported",
            }.get(error, "Genotype input has fewer variants than cluster windows")
            raise ValueError(f"{reason}: {path}")
        status = hts_close(dst)
        dst = NULL
        if status != 0:
            raise OSError(f"Cannot finish BCF output: {out}")
        return records
    finally:
        if src_gt != NULL:
            free(src_gt)
        if gt_ks.s != NULL:
            free(gt_ks.s)
        if pair_src16 != NULL:
            free(pair_src16)
        if pair_dst16 != NULL:
            free(pair_dst16)
        if sgl_src16 != NULL:
            free(sgl_src16)
        if sgl_dst16 != NULL:
            free(sgl_dst16)
        if pair_src32 != NULL:
            free(pair_src32)
        if pair_dst32 != NULL:
            free(pair_dst32)
        if sgl_src32 != NULL:
            free(sgl_src32)
        if sgl_dst32 != NULL:
            free(sgl_dst32)
        if copy_of != NULL:
            free(copy_of)
        if anc_tile != NULL:
            free(anc_tile)
        if record != NULL:
            bcf_destroy(record)
        if dst != NULL:
            hts_close(dst)
        if dst_hdr != NULL:
            bcf_hdr_destroy(dst_hdr)
        if src_hdr != NULL:
            bcf_hdr_destroy(src_hdr)
        if src != NULL:
            hts_close(src)
        if acquired_pool:
            pool.active -= 1
        elif owns_pool and tpool.pool != NULL:
            hts_tpool_destroy(tpool.pool)


### Own HTSlib pointers and fill a reusable block with the GIL released
cdef class Reader:
    cdef:
        htsFile* handle
        bcf_hdr_t* header
        bcf1_t* record
        int32_t* gt
        int cap
        int N
        int gid
        int rid0
        int64_t pos0
        kstring_t sbuf
        kstring_t line
        hapla_vcf_cache_t vcache
        bint failed, busy, save, is_vcf
    cdef readonly bint finished
    cdef readonly object htslib_version
    cdef public object samples, contigs, path, sites
    cdef public unsigned long long variants

    ### Initialize sort sentinels before opening the input
    def __cinit__(self):
        self.rid0 = -1
        self.pos0 = -1
        self.vcache.cached_rid = -1
        self.vcache.cname = NULL
        self.vcache.cname_len = 0
        self.vcache.fmt_len = 0
        self.vcache.fmt_gt_only = 0
        self.vcache.fmt_n = 0
        self.vcache.info_n = 0

    ### Validate the header and retain one reusable record and GT buffer
    def __init__(self, path, int threads = 0, bint save = False):
        cdef:
            bytes encoded
            int eof_ok
            const char* cname
        if self.busy:
            raise RuntimeError("Cannot reinitialize a reader while readInto is running")
        if self.handle != NULL or self.header != NULL or self.record != NULL:
            self._release()
        self.rid0 = -1
        self.pos0 = -1
        self.vcache.cached_rid = -1
        self.vcache.cname = NULL
        self.vcache.cname_len = 0
        self.vcache.fmt_len = 0
        self.vcache.fmt_gt_only = 0
        self.vcache.fmt_n = 0
        self.vcache.info_n = 0
        self.is_vcf = False
        self.finished = False
        self.failed = False
        self.variants = 0
        self.samples = []
        self.contigs = []
        if threads < 0:
            raise ValueError("HTSlib threads must be nonnegative")
        self.path = os.fspath(path)
        self.save = save
        self.sites = b""
        self.htslib_version = hts_version().decode("ascii")
        encoded = os.fsencode(path)
        self.handle = hts_open(encoded, b"r")
        if self.handle == NULL:
            raise OSError(f"Cannot open genotype file: {self.path}")
        try:
            eof_ok = hts_check_EOF(self.handle)
            if eof_ok == 0:
                raise ValueError(f"Truncated BGZF/BCF file (missing EOF marker): {self.path}")
            if eof_ok < 0:
                raise OSError(f"Cannot verify EOF of genotype file: {self.path}")
            if threads and hts_set_threads(self.handle, threads) != 0:
                raise OSError("HTSlib could not initialize decompression threads")
            self.header = bcf_hdr_read(self.handle)
            if self.header == NULL:
                raise ValueError(f"Invalid VCF/BCF header: {self.path}")
            self.is_vcf = hapla_hts_is_vcf(self.handle) != 0
            self.N = bcf_hdr_nsamples(self.header)
            if self.N <= 0:
                raise ValueError("VCF/BCF contains no samples")
            self.gid = bcf_hdr_id2int(self.header, BCF_DT_ID, b"GT")
            if self.gid < 0 or not bcf_hdr_idinfo_exists(self.header, BCF_HL_FMT, self.gid):
                raise ValueError("VCF/BCF header does not declare FORMAT/GT")
            self.samples = [self.header.samples[i].decode("utf-8") for i in range(self.N)]
            if len(set(self.samples)) != len(self.samples):
                raise ValueError("VCF/BCF sample IDs must be unique")
            for name in self.samples:
                if not name or any(map(str.isspace, name)):
                    raise ValueError("Sample IDs must be nonempty and contain no whitespace")
            self.contigs = []
            for i in range(self.header.n[BCF_DT_CTG]):
                cname = bcf_hdr_id2name(self.header, i)
                if cname == NULL:
                    self.contigs.append(None)
                else:
                    name = cname.decode("utf-8")
                    if not name or any(map(str.isspace, name)):
                        raise ValueError("Contig names must be nonempty and contain no whitespace")
                    self.contigs.append(name)
            self.record = bcf_init()
            if self.record == NULL:
                raise MemoryError("Cannot allocate HTSlib record")
        except:
            self._release()
            raise

    ### Close the reader when no read is in progress
    def close(self):
        if self.busy:
            raise RuntimeError("Cannot close a reader while readInto is running")
        self._release()

    ### Release native pointers once, including partially initialized readers
    cdef void _release(self) noexcept:
        if self.handle != NULL:
            hts_close(self.handle)
            self.handle = NULL
        if self.header != NULL:
            bcf_hdr_destroy(self.header)
            self.header = NULL
        if self.record != NULL:
            bcf_destroy(self.record)
            self.record = NULL
        if self.gt != NULL:
            free(self.gt)
            self.gt = NULL
            self.cap = 0
        if self.sbuf.s != NULL:
            free(self.sbuf.s)
            self.sbuf.s = NULL
            self.sbuf.l = self.sbuf.m = 0
        if self.line.s != NULL:
            free(self.line.s)
            self.line.s = NULL
            self.line.l = self.line.m = 0
        self.N = 0
        self.gid = -1
        self.is_vcf = False

    ### Release native buffers when the reader is destroyed
    def __dealloc__(self):
        self._release()

    ### Return the reader for context management
    def __enter__(self):
        return self

    ### Close the reader when its context ends
    def __exit__(self, *args):
        self.close()

    ### Fill variant-major arrays, using direct VCF/BCF fast paths or reusable INT32 GT decoding
    def readInto(
        self,
        uint8_t[:, ::1] output,
        int64_t[::1] pos,
        int32_t[::1] contigs,
        uint8_t[::1] missing,
    ):
        cdef:
            Py_ssize_t row = 0, i, size = output.shape[0]
            int status = 0, fast = 0, a = 0, b = 0, error = 0, use_avx2 = hapla_has_avx2()
            int32_t cached_rid = -1, fast_rid = 0
            int64_t fast_pos1 = 0
            bcf_fmt_t* fmt
            const int8_t* raw = NULL
            const char* cname = NULL
            const char* ref_p = NULL
            const char* alt_p = NULL
            size_t cname_len = 0, ref_len = 0, alt_len = 0
            bint decoded, is_int8
        if self.busy:
            raise RuntimeError("Concurrent calls on the same genotype reader are unsupported")
        if self.handle == NULL or self.header == NULL or self.record == NULL or self.failed:
            raise ValueError("Genotype reader is closed or failed")
        if output.shape[1] != 2 * self.N:
            raise ValueError("Genotype buffer has the wrong number of haplotypes")
        if pos.shape[0] != size or contigs.shape[0] != size or missing.shape[0] != size:
            raise ValueError("Genotype and metadata buffer lengths differ")
        self.sites = b""
        self.sbuf.l = 0
        if self.finished:
            return 0
        self.busy = True
        with nogil:
            while row < size:
                if self.is_vcf:
                    status = hapla_hts_read_line(self.handle, &self.line)
                    if status == -1:
                        self.finished = True
                        break
                    if status < -1:
                        self.record.pos = -1
                        error = 1
                        break
                    fast = hapla_parse_vcf_fast(
                        &self.line,
                        self.header,
                        self.N,
                        self.rid0,
                        self.pos0,
                        1 if self.save else 0,
                        use_avx2,
                        &self.vcache,
                        &output[row, 0],
                        &fast_pos1,
                        &fast_rid,
                        &missing[row],
                        &self.sbuf,
                    )
                    if fast == 1:
                        pos[row] = fast_pos1
                        contigs[row] = fast_rid
                        self.rid0, self.pos0 = fast_rid, fast_pos1 - 1
                        self.variants += 1
                        row += 1
                        continue
                    if fast < 0:
                        error = 9
                        break
                    status = vcf_parse(&self.line, self.header, self.record)
                    if status < 0 or self.record.errcode:
                        error = 1
                        break
                else:
                    status = bcf_read(self.handle, self.header, self.record)
                    if status == -1:
                        self.finished = True
                        break
                    if status < -1 or self.record.errcode:
                        error = 1
                        break
                if self.record.n_allele != 2:
                    error = 2
                    break
                if self.record.n_sample != self.N:
                    error = 3
                    break
                if self.record.rid < 0 or self.record.rid >= self.header.n[BCF_DT_CTG]:
                    error = 4
                    break
                if self.record.rid != cached_rid:
                    cname = bcf_hdr_id2name(self.header, self.record.rid)
                    if cname == NULL:
                        error = 4
                        break
                    cname_len = strlen(cname)
                    cached_rid = self.record.rid
                if (
                    self.record.pos < 0
                    or self.record.rid < self.rid0
                    or (self.record.rid == self.rid0 and self.record.pos < self.pos0)
                ):
                    error = 4
                    break
                is_int8 = False
                if not self.is_vcf and hapla_bcf_first_gt8(
                    self.record, self.gid, self.N, &raw
                ):
                    is_int8 = True
                    decoded = decode8(raw, &output[row, 0], self.N, &missing[row], use_avx2)
                else:
                    fmt = bcf_get_fmt_id(self.record, self.gid)
                    if fmt == NULL:
                        error = 5
                        break
                    if fmt.n != 2:
                        error = 6
                        break
                    if fmt.type == BCF_BT_INT8:
                        if fmt.size != 2 or <uint32_t>fmt.p_len < <uint32_t>(2 * self.N):
                            error = 3
                            break
                        raw = <const int8_t*>fmt.p
                        is_int8 = True
                        decoded = decode8(raw, &output[row, 0], self.N, &missing[row], use_avx2)
                    else:
                        status = bcf_get_genotypes(self.header, self.record, &self.gt, &self.cap)
                        if status != 2 * self.N:
                            error = 6
                            break
                        missing[row] = 0
                        decoded = False
                for i in range(0 if decoded else self.N):
                    if is_int8:
                        a, b = raw[2 * i], raw[2 * i + 1]
                    else:
                        a, b = self.gt[2 * i], self.gt[2 * i + 1]

                    # Missing is 0/1. Negative values include vector-end/ploidy markers
                    if a < 0 or b < 0:
                        error = 6
                        break
                    if a > 5 or b > 5:
                        error = 7
                        break

                    # Homozygous or wholly missing calls have no phase ambiguity
                    if (a >> 1) != (b >> 1) and not (b & 1):
                        error = 8
                        break
                    output[row, 2 * i] = 255 if a < 2 else (a >> 1) - 1
                    output[row, 2 * i + 1] = 255 if b < 2 else (b >> 1) - 1
                    if a < 2 or b < 2:
                        missing[row] = 1
                if error:
                    break
                if self.save:
                    if not self.is_vcf and hapla_bcf_ref_alt(
                        self.record, &ref_p, &ref_len, &alt_p, &alt_len
                    ):
                        if hapla_append_site_len(
                            &self.sbuf,
                            cname,
                            cname_len,
                            self.record.pos + 1,
                            ref_p,
                            ref_len,
                            alt_p,
                            alt_len,
                        ) < 0:
                            error = 9
                            break
                    else:
                        if (
                            bcf_unpack(self.record, BCF_UN_STR) < 0
                            or self.record.d.allele == NULL
                            or self.record.d.allele[0] == NULL
                            or self.record.d.allele[1] == NULL
                        ):
                            error = 1
                            break

                        # Format a whole read block without taking the GIL for each variant
                        if hapla_append_site(
                            &self.sbuf,
                            cname,
                            cname_len,
                            self.record.pos + 1,
                            self.record.d.allele[0],
                            self.record.d.allele[1],
                        ) < 0:
                            error = 9
                            break
                pos[row] = self.record.pos + 1
                contigs[row] = self.record.rid
                self.rid0, self.pos0 = self.record.rid, self.record.pos
                self.variants += 1
                row += 1
        self.busy = False
        if error:
            self.failed = True
            if error == 9:
                raise MemoryError("Cannot allocate the variant identity buffer")
            reason = {
                1: "Malformed or truncated VCF/BCF record",
                2: "Only biallelic variants are supported",
                3: "Malformed genotype sample buffer",
                4: "Variants must be sorted by header contig order and position",
                5: "Missing FORMAT/GT",
                6: "Only diploid GT is supported (mixed ploidy/vector-end encountered)",
                7: "GT allele index exceeds the biallelic range",
                8: "Unphased heterozygous or partially missing GT is unsupported",
            }[error]
            raise ValueError(
                f"{reason} at record {self.variants + 1}, position {self.record.pos + 1}"
            )
        if self.sbuf.l:
            self.sites = self.sbuf.s[: self.sbuf.l]
        return row
