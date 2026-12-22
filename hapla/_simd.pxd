# cython: language_level=3
# cython: boundscheck=False, wraparound=False, initializedcheck=False
# cython: cdivision=True
"""Shared compile-time and runtime SIMD dispatch helpers for native kernels."""

__author__ = "Jonas Meisner"

cdef extern from *:
    r"""
    #include <stddef.h>
    #include <stdint.h>
    #include <string.h>

    #if defined(__GNUC__) || defined(__clang__)
    #define HAPLA_RESTRICT __restrict__
    #define HAPLA_ALWAYS_INLINE __attribute__((always_inline))
    #define HAPLA_NOINLINE __attribute__((noinline))
    #define HAPLA_ALIGN(n) __attribute__((aligned(n)))
    #define HAPLA_LIKELY(x) __builtin_expect(!!(x), 1)
    #define HAPLA_UNLIKELY(x) __builtin_expect(!!(x), 0)
    #else
    #define HAPLA_RESTRICT restrict
    #define HAPLA_ALWAYS_INLINE
    #define HAPLA_NOINLINE
    #define HAPLA_ALIGN(n)
    #define HAPLA_LIKELY(x) (!!(x))
    #define HAPLA_UNLIKELY(x) (!!(x))
    #endif

    #if defined(_OPENMP) && _OPENMP >= 201307
    #define HAPLA_OMP_SIMD(...) _Pragma(#__VA_ARGS__)
    #else
    #define HAPLA_OMP_SIMD(...)
    #endif

    #if (defined(__aarch64__) || defined(__arm64__)) && \
            (defined(__ARM_NEON) || defined(__ARM_NEON__)) && \
            !defined(__AARCH64EB__) && \
            !(defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__)
    #define HAPLA_NEON 1
    #include <arm_neon.h>
    #else
    #define HAPLA_NEON 0
    #endif

    #if defined(__SSE2__)
    #define HAPLA_SSE2 1
    #include <emmintrin.h>
    #else
    #define HAPLA_SSE2 0
    #endif

    #if !defined(HAPLA_NO_DISPATCH) && \
            (defined(__x86_64__) || defined(__i386__)) && \
            (defined(__GNUC__) || defined(__clang__)) && \
            !defined(__INTEL_COMPILER) && !defined(__NVCOMPILER)
    #define HAPLA_X86_DISPATCH 1
    #else
    #define HAPLA_X86_DISPATCH 0
    #endif

    #if defined(__POPCNT__)
    #define HAPLA_POPCNT 1
    #define HAPLA_POPCNT_NATIVE 1
    #define HAPLA_TARGET_POPCNT
    #define HAPLA_TARGET_POPCNT_INL
    #elif HAPLA_X86_DISPATCH
    #define HAPLA_POPCNT 1
    #define HAPLA_POPCNT_NATIVE 0
    #define HAPLA_TARGET_POPCNT __attribute__((target("popcnt"), noinline))
    #define HAPLA_TARGET_POPCNT_INL __attribute__((target("popcnt")))
    #else
    #define HAPLA_POPCNT 0
    #define HAPLA_POPCNT_NATIVE 0
    #define HAPLA_TARGET_POPCNT
    #define HAPLA_TARGET_POPCNT_INL
    #endif

    #if defined(__AVX2__)
    #define HAPLA_AVX2 1
    #define HAPLA_AVX2_NATIVE 1
    #define HAPLA_TARGET_AVX2
    #define HAPLA_TARGET_AVX2_INL
    #elif HAPLA_X86_DISPATCH
    #define HAPLA_AVX2 1
    #define HAPLA_AVX2_NATIVE 0
    #define HAPLA_TARGET_AVX2 __attribute__((target("avx2"), noinline))
    #define HAPLA_TARGET_AVX2_INL __attribute__((target("avx2")))
    #else
    #define HAPLA_AVX2 0
    #define HAPLA_AVX2_NATIVE 0
    #define HAPLA_TARGET_AVX2
    #define HAPLA_TARGET_AVX2_INL
    #endif

    #if defined(__AVX2__) && defined(__FMA__)
    #define HAPLA_AVX2_FMA 1
    #define HAPLA_AVX2_FMA_NATIVE 1
    #define HAPLA_TARGET_AVX2_FMA
    #define HAPLA_TARGET_AVX2_FMA_INL
    #elif HAPLA_X86_DISPATCH
    #define HAPLA_AVX2_FMA 1
    #define HAPLA_AVX2_FMA_NATIVE 0
    #define HAPLA_TARGET_AVX2_FMA __attribute__((target("avx2,fma"), noinline))
    #define HAPLA_TARGET_AVX2_FMA_INL __attribute__((target("avx2,fma")))
    #else
    #define HAPLA_AVX2_FMA 0
    #define HAPLA_AVX2_FMA_NATIVE 0
    #define HAPLA_TARGET_AVX2_FMA
    #define HAPLA_TARGET_AVX2_FMA_INL
    #endif

    #if !defined(HAPLA_NO_AVX512) && \
            defined(__AVX512F__) && defined(__AVX512BW__) && \
            defined(__AVX512DQ__) && defined(__AVX512VL__) && \
            defined(__AVX2__) && defined(__FMA__)
    #define HAPLA_AVX512 1
    #define HAPLA_AVX512_NATIVE 1
    #define HAPLA_TARGET_AVX512
    #define HAPLA_TARGET_AVX512_INL
    #elif !defined(HAPLA_NO_AVX512) && HAPLA_X86_DISPATCH
    #define HAPLA_AVX512 1
    #define HAPLA_AVX512_NATIVE 0
    #define HAPLA_TARGET_AVX512 \
        __attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx2,fma"), noinline))
    #define HAPLA_TARGET_AVX512_INL \
        __attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx2,fma")))
    #else
    #define HAPLA_AVX512 0
    #define HAPLA_AVX512_NATIVE 0
    #define HAPLA_TARGET_AVX512
    #define HAPLA_TARGET_AVX512_INL
    #endif

    #if !defined(HAPLA_NO_AVX512_POPCNT) && HAPLA_AVX512 && \
            HAPLA_AVX512_NATIVE && defined(__AVX512VPOPCNTDQ__) && defined(__POPCNT__)
    #define HAPLA_AVX512_POPCNT 1
    #define HAPLA_AVX512_POPCNT_NATIVE 1
    #define HAPLA_TARGET_AVX512_POPCNT
    #define HAPLA_TARGET_AVX512_POPCNT_INL
    #elif !defined(HAPLA_NO_AVX512_POPCNT) && HAPLA_AVX512 && HAPLA_X86_DISPATCH
    #define HAPLA_AVX512_POPCNT 1
    #define HAPLA_AVX512_POPCNT_NATIVE 0
    #define HAPLA_TARGET_AVX512_POPCNT \
        __attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vpopcntdq,avx2,fma,popcnt"), noinline))
    #define HAPLA_TARGET_AVX512_POPCNT_INL \
        __attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vpopcntdq,avx2,fma,popcnt")))
    #else
    #define HAPLA_AVX512_POPCNT 0
    #define HAPLA_AVX512_POPCNT_NATIVE 0
    #define HAPLA_TARGET_AVX512_POPCNT
    #define HAPLA_TARGET_AVX512_POPCNT_INL
    #endif

    #if HAPLA_POPCNT || HAPLA_AVX2 || HAPLA_AVX2_FMA || HAPLA_AVX512 || HAPLA_AVX512_POPCNT
    #include <immintrin.h>
    #endif

    enum {
        HAPLA_CAP_POPCNT        = 1 << 0,
        HAPLA_CAP_AVX2          = 1 << 1,
        HAPLA_CAP_AVX2_FMA      = 1 << 2,
        HAPLA_CAP_AVX512        = 1 << 3,
        HAPLA_CAP_AVX512_POPCNT = 1 << 4,
        HAPLA_CAP_READY         = 1 << 30
    };

    #define HAPLA_RUNTIME_CPUID ( \
        (HAPLA_POPCNT && !HAPLA_POPCNT_NATIVE) || \
        (HAPLA_AVX2 && !HAPLA_AVX2_NATIVE) || \
        (HAPLA_AVX2_FMA && !HAPLA_AVX2_FMA_NATIVE) || \
        (HAPLA_AVX512 && !HAPLA_AVX512_NATIVE) || \
        (HAPLA_AVX512_POPCNT && !HAPLA_AVX512_POPCNT_NATIVE))

    #if HAPLA_RUNTIME_CPUID
    #include <cpuid.h>

    // Read XCR0 without requiring -mxsave at compile time
    static inline uint32_t hapla_xgetbv0(void) {
        uint32_t lo = 0, hi = 0;
        __asm__ volatile(".byte 0x0f, 0x01, 0xd0" : "=a"(lo), "=d"(hi) : "c"(0));
        return lo;
    }

    static inline int hapla_simd_caps(void) {
        static int cache = 0;
        int caps = __atomic_load_n(&cache, __ATOMIC_RELAXED);
        if (caps & HAPLA_CAP_READY) return caps;
        unsigned int a = 0, b = 0, c = 0, d = 0;
        int detected = HAPLA_CAP_READY;
        __cpuid(0, a, b, c, d);
        const unsigned int max_leaf = a;
        if (max_leaf >= 1) {
            __cpuid(1, a, b, c, d);
            const int has_popcnt = (c & (1U << 23)) != 0;
            const int osxsave = (c & (1U << 27)) != 0;
            const int has_avx = (c & (1U << 28)) != 0;
            const int has_fma = (c & (1U << 12)) != 0;
            if (has_popcnt) {
                #if HAPLA_POPCNT
                detected |= HAPLA_CAP_POPCNT;
                #endif
            }
            if (max_leaf >= 7 && osxsave && has_avx) {
                const uint32_t xcr0 = hapla_xgetbv0();
                const int os_avx = (xcr0 & 0x6U) == 0x6U;
                const int os_avx512 = (xcr0 & 0xe6U) == 0xe6U;
                __cpuid_count(7, 0, a, b, c, d);
                const int has_avx2 = (b & (1U << 5)) != 0;
                const int has_512 = ((b & (1U << 16)) != 0)
                    && ((b & (1U << 17)) != 0)
                    && ((b & (1U << 30)) != 0)
                    && ((b & (1U << 31)) != 0);
                const int has_vpopcnt = (c & (1U << 14)) != 0;
                (void)os_avx512;
                (void)has_512;
                (void)has_vpopcnt;
                if (os_avx && has_avx2) {
                    #if HAPLA_AVX2
                    detected |= HAPLA_CAP_AVX2;
                    #endif
                    if (has_fma) {
                        #if HAPLA_AVX2_FMA
                        detected |= HAPLA_CAP_AVX2_FMA;
                        #endif
                        #if HAPLA_AVX512
                        if (os_avx512 && has_512) {
                            detected |= HAPLA_CAP_AVX512;
                            #if HAPLA_AVX512_POPCNT
                            if (has_popcnt && has_vpopcnt) {
                                detected |= HAPLA_CAP_AVX512_POPCNT;
                            }
                            #endif
                        }
                        #endif
                    }
                }
            }
        }
        __atomic_store_n(&cache, detected, __ATOMIC_RELAXED);
        return detected;
    }
    #else
    static inline int hapla_simd_caps(void) {
        return HAPLA_CAP_READY
            | (HAPLA_POPCNT_NATIVE ? HAPLA_CAP_POPCNT : 0)
            | (HAPLA_AVX2_NATIVE ? HAPLA_CAP_AVX2 : 0)
            | (HAPLA_AVX2_FMA_NATIVE ? HAPLA_CAP_AVX2_FMA : 0)
            | (HAPLA_AVX512_NATIVE ? HAPLA_CAP_AVX512 : 0)
            | (HAPLA_AVX512_POPCNT_NATIVE ? HAPLA_CAP_AVX512_POPCNT : 0);
    }
    #endif

    static inline int hapla_has_popcnt(void) {
    #if HAPLA_POPCNT_NATIVE
        return 1;
    #elif HAPLA_POPCNT
        return (hapla_simd_caps() & HAPLA_CAP_POPCNT) != 0;
    #else
        return 0;
    #endif
    }

    static inline int hapla_has_avx2(void) {
    #if HAPLA_AVX2_NATIVE
        return 1;
    #elif HAPLA_AVX2
        return (hapla_simd_caps() & HAPLA_CAP_AVX2) != 0;
    #else
        return 0;
    #endif
    }

    static inline int hapla_has_avx2_fma(void) {
    #if HAPLA_AVX2_FMA_NATIVE
        return 1;
    #elif HAPLA_AVX2_FMA
        return (hapla_simd_caps() & HAPLA_CAP_AVX2_FMA) != 0;
    #else
        return 0;
    #endif
    }

    static inline int hapla_has_avx512(void) {
    #if HAPLA_AVX512_NATIVE
        return 1;
    #elif HAPLA_AVX512
        return (hapla_simd_caps() & HAPLA_CAP_AVX512) != 0;
    #else
        return 0;
    #endif
    }

    static inline int hapla_has_avx512_popcnt(void) {
    #if HAPLA_AVX512_POPCNT_NATIVE
        return 1;
    #elif HAPLA_AVX512_POPCNT
        return (hapla_simd_caps() & HAPLA_CAP_AVX512_POPCNT) != 0;
    #else
        return 0;
    #endif
    }

    static inline int hapla_has_neon(void) {
        return HAPLA_NEON;
    }

    static inline void hapla_omp_barrier(void) {
    #ifdef _OPENMP
    #pragma omp barrier
    #endif
    }
    """
    int hapla_simd_caps() noexcept nogil
    int hapla_has_popcnt() noexcept nogil
    int hapla_has_avx2() noexcept nogil
    int hapla_has_avx2_fma() noexcept nogil
    int hapla_has_avx512() noexcept nogil
    int hapla_has_avx512_popcnt() noexcept nogil
    int hapla_has_neon() noexcept nogil
    void hapla_omp_barrier() noexcept nogil
