# cython: language_level=3
# cython: boundscheck=False, wraparound=False, initializedcheck=False
"""Native HTSlib VCF/BCF I/O and deconvolution path/support kernels."""

__author__ = "Jonas Meisner"

import os

import numpy as np

from libc.stdint cimport int8_t, int16_t, int32_t, int64_t, uint8_t, uint32_t
from libc.stdlib cimport free, malloc
from libc.string cimport memcpy, memset


cdef extern from "htslib/kstring.h" nogil:
    ctypedef struct kstring_t:
        size_t l
        size_t m
        char* s
    int kputs(const char*, kstring_t*)
    int kputc(int, kstring_t*)
    int kputll(long long, kstring_t*)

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
        bcf_fmt_t* fmt
    ctypedef struct bcf1_t:
        int64_t pos
        int32_t rid
        uint32_t n_allele
        uint32_t n_sample
        uint32_t n_fmt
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
    const char* bcf_hdr_int2id(const bcf_hdr_t*, int, int)
    const char* bcf_hdr_id2name(const bcf_hdr_t*, int)
    int bcf_hdr_id2int(const bcf_hdr_t*, int, const char*)
    int bcf_hdr_idinfo_exists(const bcf_hdr_t*, int, int)
    bcf1_t* bcf_init()
    void bcf_destroy(bcf1_t*)
    int bcf_read(htsFile*, bcf_hdr_t*, bcf1_t*)
    int bcf_write(htsFile*, bcf_hdr_t*, bcf1_t*)
    int bcf_unpack(bcf1_t*, int)
    bcf_fmt_t* bcf_get_fmt_id(bcf1_t*, int)
    int bcf_get_genotypes(const bcf_hdr_t*, bcf1_t*, int32_t**, int*)
    int bcf_update_format(const bcf_hdr_t*, bcf1_t*, const char*, const void*, int, int)
    int bcf_update_genotypes(const bcf_hdr_t*, bcf1_t*, int32_t*, int)
    int BCF_BT_INT8
    int BCF_DT_CTG
    int BCF_DT_ID
    int BCF_HL_FMT
    int BCF_HT_STR
    int BCF_UN_STR
    int BCF_UN_FMT


cdef extern from *:
    r"""
    #include <math.h>
    #include <stdint.h>
    #include <stdio.h>
    #include <stdlib.h>
    #include <string.h>

    static inline int hapla_decode8(
        const int8_t *__restrict raw,
        uint8_t *__restrict output,
        int samples,
        uint8_t *__restrict missing
    ) {
        uint8_t invalid = 0, absent = 0;
        for (int i = 0; i < samples; i++) {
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

    static inline int hapla_validate_gt8(const int8_t *__restrict raw, Py_ssize_t samples) {
        uint8_t invalid = 0;
        for (Py_ssize_t i = 0; i < samples; i++) {
            uint8_t a = (uint8_t)raw[2 * i];
            uint8_t b = (uint8_t)raw[2 * i + 1];
            uint8_t aa = a >> 1;
            uint8_t bb = b >> 1;
            invalid |= (uint8_t)((a > 5u) | (b > 5u) | ((aa != bb) & ((b & 1u) == 0u)));
        }
        return invalid == 0;
    }

    typedef struct {
        FILE *fp;
        char *buf;
        size_t pos;
        size_t len;
        size_t cap;
        int eof;
        int io_err;
    } hapla_txt_t;

    static inline int hapla_txt_refill(hapla_txt_t *r) {
        if (r->eof) return 0;
        size_t rem = r->len - r->pos;
        if (rem > 0 && r->pos > 0) {
            memmove(r->buf, r->buf + r->pos, rem);
        }
        r->pos = 0;
        r->len = rem;
        size_t want = r->cap - rem;
        size_t got = fread(r->buf + rem, 1, want, r->fp);
        r->len += got;
        if (got < want) {
            if (ferror(r->fp)) r->io_err = 1;
            r->eof = 1;
        }
        return r->len > 0;
    }

    static inline int hapla_txt_ensure(hapla_txt_t *r, size_t need) {
        if (r->len - r->pos < need && !r->eof) {
            hapla_txt_refill(r);
        }
        return r->pos < r->len;
    }

    static inline void hapla_txt_skip_comment(hapla_txt_t *r) {
        while (1) {
            while (r->pos < r->len) {
                char ch = r->buf[r->pos];
                if (ch == '\n') return;
                r->pos++;
            }
            if (!hapla_txt_refill(r)) return;
        }
    }

    static inline int hapla_txt_skip_blank_and_comments(hapla_txt_t *r) {
        while (1) {
            if (r->pos >= r->len && !hapla_txt_refill(r)) return 0;
            char ch = r->buf[r->pos];
            if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n' || ch == '\f' || ch == '\v') {
                r->pos++;
            } else if (ch == '#') {
                hapla_txt_skip_comment(r);
            } else {
                return 1;
            }
        }
    }

    static inline void hapla_txt_skip_hspace(hapla_txt_t *r) {
        while (1) {
            while (r->pos < r->len) {
                char ch = r->buf[r->pos];
                if (ch != ' ' && ch != '\t' && ch != '\v' && ch != '\f') return;
                r->pos++;
            }
            if (!hapla_txt_refill(r)) return;
        }
    }

    static inline int hapla_txt_is_delim(char ch) {
        return ch == ' ' || ch == '\t' || ch == '\v' || ch == '\f'
            || ch == '\n' || ch == '\r' || ch == '#';
    }

    static inline int hapla_txt_finish_row(hapla_txt_t *r) {
        hapla_txt_skip_hspace(r);
        if (r->pos < r->len && r->buf[r->pos] == '#') {
            hapla_txt_skip_comment(r);
        }
        if (r->pos < r->len) {
            char endc = r->buf[r->pos];
            if (endc == '\r') {
                r->pos++;
                if (hapla_txt_ensure(r, 1) && r->buf[r->pos] == '\n') r->pos++;
            } else if (endc == '\n') {
                r->pos++;
            } else {
                return 2;
            }
        }
        return 0;
    }

    static inline int hapla_txt_finish_eof(hapla_txt_t *r) {
        if (hapla_txt_skip_blank_and_comments(r)) return 2;
        return r->io_err ? 1 : 0;
    }

    // Returns: 0 OK, 1 IO error, 2 dimension mismatch, 3 invalid label, 4 OOM
    static int hapla_read_path_file(
        const char *path,
        int16_t *__restrict out,
        Py_ssize_t H,
        Py_ssize_t W,
        int K
    ) {
        FILE *fp = fopen(path, "rb");
        if (!fp) return 1;
        size_t cap = 1024 * 1024;
        char *buf = (char *)malloc(cap);
        if (!buf) {
            fclose(fp);
            return 4;
        }
        hapla_txt_t r = {fp, buf, 0, 0, cap, 0, 0};
        int status = 0;
        int k_fast = (K < 10) ? K : 10;

        for (Py_ssize_t row = 0; row < H; row++) {
            if (!hapla_txt_skip_blank_and_comments(&r)) {
                status = r.io_err ? 1 : 2;
                break;
            }
            int16_t *__restrict dst = out + row * W;
            Py_ssize_t col = 0;
            while (col < W) {
                // Parse space-separated 1-digit, 2-digit, and -1 labels directly
                if (r.len > 64 && r.pos < r.len - 64) {
                    const char *__restrict b = r.buf;
                    size_t pos = r.pos;
                    size_t safe = r.len - 64;
                    while (col < W && pos < safe) {
                        unsigned char c0 = (unsigned char)b[pos];
                        unsigned char c1 = (unsigned char)b[pos + 1];
                        if ((unsigned char)(c0 - '0') < (unsigned char)k_fast && c1 == ' ') {
                            dst[col++] = (int16_t)(c0 - '0');
                            pos += 2;
                        } else if (c0 == '-' && c1 == '1' && b[pos + 2] == ' ') {
                            dst[col++] = -1;
                            pos += 3;
                        } else if (K > 10 && (unsigned char)(c0 - '1') <= 8u
                                   && (unsigned char)(c1 - '0') <= 9u && b[pos + 2] == ' ') {
                            int v = (c0 - '0') * 10 + (c1 - '0');
                            if (v < K) {
                                dst[col++] = (int16_t)v;
                                pos += 3;
                            } else {
                                break;
                            }
                        } else {
                            break;
                        }
                    }
                    r.pos = pos;
                    if (col >= W) break;
                }
                if (col > 0) hapla_txt_skip_hspace(&r);
                if (!hapla_txt_ensure(&r, 64)) {
                    status = r.io_err ? 1 : 2;
                    break;
                }
                char ch = r.buf[r.pos];
                if (ch == '\n' || ch == '\r' || ch == '#') {
                    status = 2;
                    break;
                }
                int neg = 0;
                if (ch == '-') {
                    neg = 1;
                    r.pos++;
                } else if (ch == '+') {
                    r.pos++;
                }
                if (r.pos >= r.len) {
                    status = 3;
                    break;
                }
                unsigned char d = (unsigned char)r.buf[r.pos];
                if (d < '0' || d > '9') {
                    status = 3;
                    break;
                }
                int64_t val = 0;
                while (r.pos < r.len) {
                    d = (unsigned char)r.buf[r.pos];
                    if (d < '0' || d > '9') break;
                    if (val < 1000000000LL) val = val * 10 + (d - '0');
                    r.pos++;
                    if (r.pos >= r.len && !r.eof) hapla_txt_refill(&r);
                }
                if (r.pos < r.len && !hapla_txt_is_delim(r.buf[r.pos])) {
                    status = 3;
                    break;
                }
                if (neg) val = -val;
                if (val < -1 || val >= K) {
                    status = 3;
                    break;
                }
                dst[col++] = (int16_t)val;
                if (col < W && r.pos < r.len && r.buf[r.pos] == ' ') r.pos++;
            }
            if (status) break;
            status = hapla_txt_finish_row(&r);
            if (status) break;
        }
        if (status == 0) status = hapla_txt_finish_eof(&r);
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

    // Returns: 0 OK, 1 IO error, 2 dimension mismatch, 3 invalid support value, 4 OOM
    static int hapla_apply_support_file(
        const char *path,
        int16_t *__restrict arr,
        Py_ssize_t H,
        Py_ssize_t W,
        double threshold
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
        size_t cap = 1024 * 1024;
        char *buf = (char *)malloc(cap);
        if (!buf) {
            fclose(fp);
            return 4;
        }
        hapla_txt_t r = {fp, buf, 0, 0, cap, 0, 0};
        int status = 0;

        for (Py_ssize_t row = 0; row < H; row++) {
            if (!hapla_txt_skip_blank_and_comments(&r)) {
                status = r.io_err ? 1 : 2;
                break;
            }
            int16_t *__restrict dst = arr + row * W;
            Py_ssize_t col = 0;
            while (col < W) {
                // Parse space-separated [0, 1] decimals directly
                if (r.len > 64 && r.pos < r.len - 64) {
                    const char *__restrict b = r.buf;
                    size_t pos = r.pos;
                    size_t safe = r.len - 64;
                    while (col < W && pos < safe) {
                        char c0 = b[pos];
                        if ((c0 == '0' || c0 == '1') && b[pos + 1] == '.') {
                            uint64_t mant = (uint64_t)(c0 - '0');
                            size_t p = pos + 2;
                            int frac = 0;
                            while (frac < 14) {
                                unsigned char d = (unsigned char)(b[p] - '0');
                                if (d > 9u) break;
                                mant = mant * 10ULL + (uint64_t)d;
                                frac++;
                                p++;
                            }
                            if (b[p] == ' ') {
                                status = hapla_check_support(
                                    mant, frac, t_lo, t_hi, threshold, &dst[col]
                                );
                                if (status) break;
                                col++;
                                pos = p + 1;
                            } else {
                                break;
                            }
                        } else {
                            break;
                        }
                    }
                    r.pos = pos;
                    if (status || col >= W) break;
                }
                if (col > 0) hapla_txt_skip_hspace(&r);
                if (!hapla_txt_ensure(&r, 128)) {
                    status = r.io_err ? 1 : 2;
                    break;
                }
                char ch = r.buf[r.pos];
                if (ch == '\n' || ch == '\r' || ch == '#') {
                    status = 2;
                    break;
                }
                size_t start = r.pos;
                double val = -1.0;
                int fast_ok = 0;
                if ((unsigned char)(ch - '0') <= 9u) {
                    uint64_t mant = 0;
                    int ndig = 0, frac = 0, seen_dot = 0;
                    size_t p = start;
                    while (p < r.len) {
                        unsigned char c = (unsigned char)r.buf[p];
                        if ((unsigned char)(c - '0') <= 9u) {
                            if (ndig < 15) {
                                mant = mant * 10u + (unsigned)(c - '0');
                                ndig++;
                                if (seen_dot) frac++;
                            } else {
                                ndig = 16;
                                break;
                            }
                            p++;
                        } else if (c == '.' && !seen_dot) {
                            seen_dot = 1;
                            p++;
                        } else {
                            break;
                        }
                    }
                    if (ndig <= 15 && (p == r.len || hapla_txt_is_delim(r.buf[p]))) {
                        if (p == r.len && !r.eof) {
                            // Fall through to strtod when token spans refill
                        } else {
                            status = hapla_check_support(
                                mant, frac, t_lo, t_hi, threshold, &dst[col]
                            );
                            if (status) break;
                            r.pos = p;
                            fast_ok = 1;
                        }
                    }
                }
                if (!fast_ok) {
                    char tok[256];
                    size_t tlen = 0;
                    while (1) {
                        if (r.pos >= r.len && !hapla_txt_refill(&r)) break;
                        char c = r.buf[r.pos];
                        if (hapla_txt_is_delim(c)) break;
                        if (tlen >= 255) { status = 3; break; }
                        tok[tlen++] = c;
                        r.pos++;
                    }
                    if (status) break;
                    tok[tlen] = '\0';
                    const char *pchk = (tok[0] == '+' || tok[0] == '-') ? tok + 1 : tok;
                    if (pchk[0] == '0' && (pchk[1] == 'x' || pchk[1] == 'X')) {
                        status = 3;
                        break;
                    }
                    char *endp = NULL;
                    val = strtod(tok, &endp);
                    if (tlen == 0 || endp != tok + tlen) {
                        status = 3;
                        break;
                    }
                    if (!isfinite(val) || val < 0.0 || val > 1.0) {
                        status = 3;
                        break;
                    }
                    if (val < threshold) {
                        dst[col] = -1;
                    }
                }
                col++;
                if (col < W && r.pos < r.len && r.buf[r.pos] == ' ') r.pos++;
            }
            if (status) break;
            status = hapla_txt_finish_row(&r);
            if (status) break;
        }
        if (status == 0) status = hapla_txt_finish_eof(&r);
        free(buf);
        fclose(fp);
        return status;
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
        int64_t min_bp
    ) {
        int use_bp = beg_bp != NULL && end_bp != NULL && min_bp > 0;
        if ((min_len <= 1 && !use_bp) || W <= 0 || H <= 0) return;
        for (Py_ssize_t h = 0; h < H; h++) {
            int16_t *__restrict row = arr + h * W;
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
    }

    static int hapla_write_path_file(
        const char *path,
        const int16_t *__restrict arr,
        Py_ssize_t H,
        Py_ssize_t W
    ) {
        FILE *fp = fopen(path, "wb");
        if (!fp) return 1;
        size_t cap = 1024 * 1024;
        char *buf = (char *)malloc(cap);
        if (!buf) {
            fclose(fp);
            return 2;
        }
        size_t pos = 0;
        int err = 0;
        for (Py_ssize_t h = 0; h < H && !err; h++) {
            const int16_t *__restrict row = arr + h * W;
            for (Py_ssize_t w = 0; w < W; w++) {
                if (pos > cap - 32) {
                    if (fwrite(buf, 1, pos, fp) != pos) { err = 1; break; }
                    pos = 0;
                }
                int v = (int)row[w];
                if (v == -1) {
                    buf[pos++] = '-';
                    buf[pos++] = '1';
                } else if (v >= 0 && v < 10) {
                    buf[pos++] = (char)('0' + v);
                } else if (v >= 10 && v < 100) {
                    buf[pos++] = (char)('0' + v / 10);
                    buf[pos++] = (char)('0' + v % 10);
                } else if (v >= 100 && v < 256) {
                    int h_d = v / 100;
                    int r_d = v - h_d * 100;
                    buf[pos++] = (char)('0' + h_d);
                    buf[pos++] = (char)('0' + r_d / 10);
                    buf[pos++] = (char)('0' + r_d % 10);
                } else {
                    int n = snprintf(buf + pos, 16, "%d", v);
                    if (n < 0 || n >= 16) { err = 1; break; }
                    pos += (size_t)n;
                }
                buf[pos++] = (w + 1 == W) ? '\n' : ' ';
            }
            if (W == 0) {
                if (pos > cap - 4) {
                    if (fwrite(buf, 1, pos, fp) != pos) { err = 1; break; }
                    pos = 0;
                }
                buf[pos++] = '\n';
            }
        }
        if (!err && pos > 0 && fwrite(buf, 1, pos, fp) != pos) err = 1;
        free(buf);
        if (fclose(fp) != 0) err = 1;
        return err;
    }

    static void hapla_deconv_weights(
        const int16_t *__restrict ancestry,
        const int64_t *__restrict widths,
        int64_t *__restrict counts,
        Py_ssize_t N,
        Py_ssize_t W,
        Py_ssize_t K
    ) {
        if (N <= 0 || W <= 0 || K <= 0) return;
        for (Py_ssize_t i = 0; i < N; i++) {
            const int16_t *__restrict r0 = ancestry + (2 * i) * W;
            const int16_t *__restrict r1 = ancestry + (2 * i + 1) * W;
            int64_t *__restrict cnt = counts + i * K;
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
    }
    """
    int hapla_decode8(const int8_t*, uint8_t*, int, uint8_t*) noexcept nogil
    int hapla_validate_gt8(const int8_t*, Py_ssize_t) noexcept nogil
    int hapla_read_path_file(const char*, int16_t*, Py_ssize_t, Py_ssize_t, int) noexcept nogil
    int hapla_apply_support_file(
        const char*, int16_t*, Py_ssize_t, Py_ssize_t, double
    ) noexcept nogil
    void hapla_filter_tracts(
        int16_t*, Py_ssize_t, Py_ssize_t, Py_ssize_t, const int64_t*, Py_ssize_t,
        const int64_t*, const int64_t*, int64_t
    ) noexcept nogil
    int hapla_write_path_file(const char*, const int16_t*, Py_ssize_t, Py_ssize_t) noexcept nogil
    void hapla_deconv_weights(
        const int16_t*, const int64_t*, int64_t*, Py_ssize_t, Py_ssize_t, Py_ssize_t
    ) noexcept nogil


### Decode phased INT8 GT and diagnose invalid rows with auto-vectorizable C loop
cdef inline bint decode8(
    const int8_t* raw,
    uint8_t* output,
    int samples,
    uint8_t* missing,
) noexcept nogil:
    return hapla_decode8(raw, output, samples, missing) != 0


### Read and validate a (2*N, W) integer ancestry path file directly in C
def readPathFile(path, Py_ssize_t H, Py_ssize_t W, int K):
    cdef:
        bytes encoded = os.fsencode(path)
        const char* c_path = encoded
        int16_t[:, ::1] out
        int status
    if H < 1 or W < 1 or K < 1 or K > 32767:
        raise ValueError(f"Invalid matrix dimensions: {path}")
    out = np.empty((H, W), dtype=np.int16)
    with nogil:
        status = hapla_read_path_file(c_path, &out[0, 0], H, W, K)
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
def applySupportFile(path, int16_t[:, ::1] arr, double threshold):
    cdef:
        bytes encoded = os.fsencode(path)
        const char* c_path = encoded
        Py_ssize_t H = arr.shape[0], W = arr.shape[1]
        int status
    if H < 1 or W < 1:
        raise ValueError(f"Invalid matrix dimensions: {path}")
    with nogil:
        status = hapla_apply_support_file(c_path, &arr[0, 0], H, W, threshold)
    if status == 1:
        raise OSError(f"Cannot read call-support file: {path}")
    if status == 2:
        raise ValueError(f"Invalid matrix dimensions: {path}")
    if status == 3:
        raise ValueError(f"Invalid call-support matrix: {path}")
    if status == 4:
        raise MemoryError("Cannot allocate call-support read buffer")


### Mask heterozygous or missing ancestry pairs in place
def filterHomozygous(int16_t[:, ::1] arr):
    cdef:
        Py_ssize_t H = arr.shape[0], W = arr.shape[1], N = H >> 1, i, w
        int16_t* r0
        int16_t* r1
        int16_t a
    if H % 2:
        raise ValueError("Homozygous filtering requires diploid haplotype rows")
    if N == 0 or W == 0:
        return
    with nogil:
        for i in range(N):
            r0 = &arr[2 * i, 0]
            r1 = &arr[2 * i + 1, 0]
            for w in range(W):
                a = r0[w]
                if a < 0 or a != r1[w]:
                    r0[w] = -1
                    r1[w] = -1


### Mask ancestry tracts shorter than min_len windows or spanning fewer than min_bp base pairs
### (first window start to last window end) within chromosome segments in place
def filterTracts(
    int16_t[:, ::1] arr, Py_ssize_t min_len, breaks=(), bounds=None, int64_t min_bp=0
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
        hapla_filter_tracts(&arr[0, 0], H, W, min_len, brk_ptr, nb, beg_ptr, end_ptr, min_bp)


### Write an int16 ancestry path matrix in exact space-separated integer format
def writePathFile(path, const int16_t[:, ::1] arr):
    cdef:
        bytes encoded = os.fsencode(path)
        const char* c_path = encoded
        Py_ssize_t H = arr.shape[0], W = arr.shape[1]
        const int16_t* ptr = &arr[0, 0] if H > 0 and W > 0 else NULL
        int err
    with nogil:
        err = hapla_write_path_file(c_path, ptr, H, W)
    if err == 2:
        raise MemoryError("Cannot allocate path output buffer")
    if err != 0:
        raise OSError(f"Cannot write ancestry path file: {path}")


### Count retained haplotypes once per sample and window
def deconvWeights(
    const int16_t[:, ::1] ancestry,
    const int64_t[::1] widths,
    int64_t[:, ::1] counts,
):
    cdef Py_ssize_t N = counts.shape[0], K = counts.shape[1], W = widths.shape[0]
    if ancestry.shape[0] != 2 * N or ancestry.shape[1] != W:
        raise ValueError("Ancestry paths and window widths differ")
    if N == 0 or W == 0 or K == 0:
        return
    with nogil:
        hapla_deconv_weights(&ancestry[0, 0], &widths[0], &counts[0, 0], N, W, K)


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


### Fill one output block without materializing the expanded chromosome
def expandDeconv(
    const uint8_t[:, ::1] labels,
    const int16_t[:, ::1] ancestry,
    const int32_t[:, ::1] selected,
    uint8_t[:, ::1] out,
    Py_ssize_t beg,
    bint include_original = False,
):
    cdef:
        Py_ssize_t N = labels.shape[1] // 2, W = labels.shape[0], S = selected.shape[0]
        Py_ssize_t w, w0, wb, j, i, k, off = 2 * N if include_original else 0
        Py_ssize_t out_stride = off + 2 * S
        Py_ssize_t lbl_stride = labels.shape[1], anc_stride = ancestry.shape[1]
        Py_ssize_t max_k = -1, K_span = 0
        int32_t* copy_of = NULL
        bint use_map = True
        int32_t dst_j
        int16_t a0, a1
        uint8_t* out_ptr
        const uint8_t* lbl_ptr
        const int16_t* anc_ptr
        const int16_t* ar0
        const int16_t* ar1
    if (
        labels.shape[1] % 2 or selected.shape[1] != 2 or ancestry.shape[0] != 2 * N or beg < 0
        or beg + W > anc_stride or out.shape[0] != W or out.shape[1] != out_stride
    ):
        raise ValueError("Invalid deconvolution block dimensions")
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
        S > 0
        and max_k < 256
        and N > 0
        and N * (max_k + 1) <= 16 * 1024 * 1024
        and W * S > N * (max_k + 1)
    ):
        K_span = max_k + 1
        copy_of = _buildCopyMap(selected, S, N, K_span)
    use_map = copy_of != NULL

    try:
        with nogil:
            if include_original and off > 0:
                for w in range(W):
                    memcpy(out_ptr + w * out_stride, lbl_ptr + w * lbl_stride, <size_t>off)
            if S == 0:
                pass
            elif use_map:
                for w in range(W):
                    memset(out_ptr + w * out_stride + off, 255, <size_t>(2 * S))
                w0 = 0
                while w0 < W:
                    wb = min(<Py_ssize_t>64, W - w0)
                    for i in range(N):
                        ar0 = anc_ptr + (2 * i) * anc_stride + beg + w0
                        ar1 = anc_ptr + (2 * i + 1) * anc_stride + beg + w0
                        for w in range(wb):
                            a0 = ar0[w]
                            if 0 <= a0 < K_span:
                                dst_j = copy_of[i * K_span + a0]
                                if dst_j >= 0:
                                    out_ptr[(w0 + w) * out_stride + off + 2 * dst_j] = (
                                        lbl_ptr[(w0 + w) * lbl_stride + 2 * i]
                                    )
                            a1 = ar1[w]
                            if 0 <= a1 < K_span:
                                dst_j = copy_of[i * K_span + a1]
                                if dst_j >= 0:
                                    out_ptr[(w0 + w) * out_stride + off + 2 * dst_j + 1] = (
                                        lbl_ptr[(w0 + w) * lbl_stride + 2 * i + 1]
                                    )
                    w0 += wb
            else:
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
        int8_t* raw = NULL
        int32_t* src_gt = NULL
        int32_t* dst_gt = NULL
        int32_t* act_src = NULL
        int32_t* act_dst = NULL
        int32_t* copy_of = NULL
        int16_t* anc_tile = NULL
        int cap = 0, status = 0, error = 0, eof_ok = 0
        Py_ssize_t N, W, S, out_n, off, i, j, m, n_act = 0, w = 0, seen = 0, records = 0
        Py_ssize_t max_k = -1, K_span = 0, tile_cap = 0, tile_w0 = -1, tile_len = 0, tw, h_row
        bint use_map = True
        int32_t a, b, k, gid, d_idx, dst_j
        int16_t a0, a1
        const int16_t* anc_ptr = NULL
        const int16_t* tile_row = NULL
        const int16_t* src_row = NULL
        const char* tag
        const int64_t[:, ::1] bounds = None
        int32_t[::1] rids = None

    tpool.pool = NULL
    tpool.qsize = 0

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
    if not out_n or N > 1073741823 or out_n > 1073741823 or len(set(copy_ids)) != S:
        raise ValueError("Invalid output sample count or duplicate sample IDs")
    if windows is not None and len(windows) != W:
        raise ValueError("Window coordinates do not match ancestry paths")
    anc_ptr = &ancestry[0, 0]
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
        if tpool.pool != NULL and hts_set_opt(src, HTS_OPT_THREAD_POOL, &tpool) != 0:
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
        dst = hts_open(dst_name, b"wb")
        if dst == NULL:
            raise OSError(f"Cannot create BCF output: {out}")
        if tpool.pool != NULL and hts_set_opt(dst, HTS_OPT_THREAD_POOL, &tpool) != 0:
            raise OSError("HTSlib could not attach compression thread pool")
        if bcf_hdr_write(dst, dst_hdr) != 0:
            raise OSError("Cannot write BCF header")
        record = bcf_init()
        dst_gt = <int32_t*>malloc(<size_t>(2 * out_n) * sizeof(int32_t))
        act_src = <int32_t*>malloc(<size_t>max(<Py_ssize_t>1, 2 * S) * sizeof(int32_t))
        act_dst = <int32_t*>malloc(<size_t>max(<Py_ssize_t>1, 2 * S) * sizeof(int32_t))
        if record == NULL or dst_gt == NULL or act_src == NULL or act_dst == NULL:
            raise MemoryError("Cannot allocate BCF deconvolution buffers")
        if S > 0 and max_k < 256 and N * (max_k + 1) <= 16 * 1024 * 1024:
            K_span = max_k + 1
            tile_cap = min(<Py_ssize_t>64, max(<Py_ssize_t>1, (2 * 1024 * 1024) // (4 * N)))
            anc_tile = <int16_t*>malloc(<size_t>(tile_cap * 2 * N) * sizeof(int16_t))
            if anc_tile != NULL:
                copy_of = _buildCopyMap(selected, S, N, K_span)
        use_map = copy_of != NULL and anc_tile != NULL
        with nogil:
            # Initialize ancestry-copy slots once to phased missing (0, 1) = .|.
            for j in range(S):
                dst_gt[2 * (off + j)] = 0
                dst_gt[2 * (off + j) + 1] = 1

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
                    for m in range(n_act):
                        d_idx = act_dst[m]
                        dst_gt[d_idx] = d_idx & 1
                    n_act = 0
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
                            if 0 <= a0 < K_span:
                                dst_j = copy_of[i * K_span + a0]
                                if dst_j >= 0:
                                    act_src[n_act] = <int32_t>(2 * i)
                                    act_dst[n_act] = <int32_t>(2 * (off + dst_j))
                                    n_act += 1
                            a1 = tile_row[2 * i + 1]
                            if 0 <= a1 < K_span:
                                dst_j = copy_of[i * K_span + a1]
                                if dst_j >= 0:
                                    act_src[n_act] = <int32_t>(2 * i + 1)
                                    act_dst[n_act] = <int32_t>(2 * (off + dst_j) + 1)
                                    n_act += 1
                    else:
                        for j in range(S):
                            i = selected[j, 0]
                            k = selected[j, 1]
                            if ancestry[2 * i, w] == k:
                                act_src[n_act] = <int32_t>(2 * i)
                                act_dst[n_act] = <int32_t>(2 * (off + j))
                                n_act += 1
                            if ancestry[2 * i + 1, w] == k:
                                act_src[n_act] = <int32_t>(2 * i + 1)
                                act_dst[n_act] = <int32_t>(2 * (off + j) + 1)
                                n_act += 1

                fmt = bcf_get_fmt_id(record, gid)
                if fmt == NULL or fmt.n != 2:
                    error = 2
                    break
                if (
                    fmt.type == BCF_BT_INT8
                    and fmt.size == 2
                    and <uint32_t>fmt.p_len >= <uint32_t>(2 * N)
                ):
                    raw = <int8_t*>fmt.p
                    if not hapla_validate_gt8(raw, N):
                        error = 9
                        break
                    if include_original:
                        for i in range(2 * N):
                            dst_gt[i] = <int32_t>raw[i]
                    for m in range(n_act):
                        i = act_dst[m]
                        dst_gt[i] = ((<int32_t>raw[act_src[m]]) & ~1) | (<int32_t>(i & 1))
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
                        memcpy(dst_gt, src_gt, <size_t>(2 * N) * sizeof(int32_t))
                    for m in range(n_act):
                        i = act_dst[m]
                        dst_gt[i] = (src_gt[act_src[m]] & ~1) | (<int32_t>(i & 1))

                # Remove any non-GT sample FORMAT fields before expanding the sample axis
                if record.n_fmt > 1:
                    if bcf_unpack(record, BCF_UN_FMT) < 0:
                        error = 1
                        break
                    for i in range(record.n_fmt - 1, -1, -1):
                        if record.d.fmt[i].id != gid:
                            if (
                                record.d.fmt[i].id < 0
                                or record.d.fmt[i].id >= src_hdr.n[BCF_DT_ID]
                            ):
                                error = 4
                                break
                            tag = bcf_hdr_int2id(src_hdr, BCF_DT_ID, record.d.fmt[i].id)
                            if (
                                tag == NULL
                                or bcf_update_format(src_hdr, record, tag, NULL, 0, BCF_HT_STR) < 0
                            ):
                                error = 4
                                break
                    if error:
                        break

                if bcf_update_genotypes(dst_hdr, record, dst_gt, 2 * out_n) != 0:
                    error = 5
                    break
                if bcf_write(dst, dst_hdr, record) != 0:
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
                4: "Cannot remove unsupported sample FORMAT fields",
                5: "Cannot update output genotypes",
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
        if dst_gt != NULL:
            free(dst_gt)
        if act_src != NULL:
            free(act_src)
        if act_dst != NULL:
            free(act_dst)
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
        bint failed, busy, save
    cdef readonly bint finished
    cdef readonly object htslib_version
    cdef public object samples, contigs, path, sites
    cdef public unsigned long long variants

    ### Initialize sort sentinels before opening the input
    def __cinit__(self):
        self.rid0 = -1
        self.pos0 = -1

    ### Validate the header and retain one reusable record and GT buffer
    def __init__(self, path, int threads = 0, bint save = False):
        cdef:
            bytes encoded
            int eof_ok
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
        cdef const char* cname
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
        if self.sbuf.s != NULL:
            free(self.sbuf.s)
            self.sbuf.s = NULL
            self.sbuf.l = self.sbuf.m = 0

    ### Release native buffers when the reader is destroyed
    def __dealloc__(self):
        self._release()

    ### Return the reader for context management
    def __enter__(self):
        return self

    ### Close the reader when its context ends
    def __exit__(self, *args):
        self.close()

    ### Fill variant-major arrays, using direct INT8 or reusable INT32 GT decoding
    def readInto(
        self,
        uint8_t[:, ::1] output,
        int64_t[::1] pos,
        int32_t[::1] contigs,
        uint8_t[::1] missing,
    ):
        cdef:
            Py_ssize_t row = 0, i, size = output.shape[0]
            int status = 0, a = 0, b = 0, error = 0
            bcf_fmt_t* fmt
            int8_t* raw = NULL
            const char* cname = NULL
            bint decoded
        if self.busy:
            raise RuntimeError("Concurrent calls on the same genotype reader are unsupported")
        if self.handle == NULL or self.failed:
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
                cname = bcf_hdr_id2name(self.header, self.record.rid)
                if cname == NULL:
                    error = 4
                    break
                if (
                    self.record.pos < 0
                    or self.record.rid < self.rid0
                    or (self.record.rid == self.rid0 and self.record.pos < self.pos0)
                ):
                    error = 4
                    break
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
                    raw = <int8_t*>fmt.p
                    decoded = decode8(raw, &output[row, 0], self.N, &missing[row])
                else:
                    status = bcf_get_genotypes(self.header, self.record, &self.gt, &self.cap)
                    if status != 2 * self.N:
                        error = 6
                        break
                    missing[row] = 0
                    decoded = False
                for i in range(0 if decoded else self.N):
                    if fmt.type == BCF_BT_INT8:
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
                    if (
                        bcf_unpack(self.record, BCF_UN_STR) < 0
                        or self.record.d.allele == NULL
                        or self.record.d.allele[0] == NULL
                        or self.record.d.allele[1] == NULL
                    ):
                        error = 1
                        break

                    # Format a whole read block without taking the GIL for each variant
                    status = kputs(cname, &self.sbuf)
                    status |= kputc(9, &self.sbuf)
                    status |= kputll(self.record.pos + 1, &self.sbuf)
                    status |= kputc(9, &self.sbuf)
                    status |= kputs(self.record.d.allele[0], &self.sbuf)
                    status |= kputc(9, &self.sbuf)
                    status |= kputs(self.record.d.allele[1], &self.sbuf)
                    status |= kputc(10, &self.sbuf)
                    if status < 0:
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
