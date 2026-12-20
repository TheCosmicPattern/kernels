/*
 * mersenne_tess.h — Non-Cryptographic Order-Carrying Emergent Tamper Localizer (C99)
 *
 * Honest Engineering Scope (Read First!):
 *   This is NOT a cryptographic hash (do NOT use for adversarial security or signatures).
 *   It is a fast, zero-float, zero-multiply, zero-divide algebraic bit-rot / shard-tamper
 *   localizer over Mersenne widths w = 2^r - 1 (like xxHash / CRC / Rabin CDC with exact
 *   composition F(a || b) = rotl_w(F(a), |b|) ^ F(b) and an emergent hierarchy requiring
 *   zero fixed block boundaries).
 *
 * Algebraic Law:
 *   - State recurrence: acc_{t+1} = rotl_w(acc_t, 1) ^ fold_w(x_t)
 *   - Composition law:  F(a || b) = rotl_w(F(a), |b|) ^ F(b)
 *   - Mersenne modulo:  k mod (2^r - 1) via bit-folding (zero udiv, zero mul)
 *   - Emergent closure: d = (acc ^ mirror_w(acc)) & mask(w >> 1)
 *       d == 0            -> palindrome closure (tag = 0xFE)
 *       (d & (d - 1))==0  -> unique mirror-pair closure (tag = ctz(d))
 *
 * Dependencies: <stddef.h>, <stdint.h> only (freestanding C99, zero libc, zero float/mul/div).
 * License: Apache-2.0
 */
#ifndef MERSENNE_TESS_H
#define MERSENNE_TESS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

static inline uint64_t mtess_mask(int m) {
    return (m >= 64) ? ~0ULL : ((1ULL << m) - 1ULL);
}

/* Exact k mod w for Mersenne width w = 2^r - 1 using bit-folding (zero div/mul). */
static inline int mtess_mod_mersenne(uint64_t k, int w) {
    if (w <= 1) return 0;
    int r = 64 - __builtin_clzll((uint64_t)w);
    uint64_t wm = (uint64_t)w;
    while (k > wm) {
        k = (k & wm) + (k >> r);
    }
    if (k == wm) k = 0ULL;
    return (int)k;
}

static inline uint64_t mtess_rotl1(uint64_t v, int w) {
    if (w <= 1) return v & 1ULL;
    uint64_t msk = mtess_mask(w);
    v &= msk;
    return ((v << 1) | (v >> (w - 1))) & msk;
}

static inline uint64_t mtess_rotl_k(uint64_t v, uint64_t k, int w) {
    uint64_t msk = mtess_mask(w);
    v &= msk;
    int s = mtess_mod_mersenne(k, w);
    if (s == 0) return v;
    return ((v << s) | (v >> (w - s))) & msk;
}

static inline uint64_t mtess_mirror(uint64_t v, int m) {
#if defined(__clang__) && __has_builtin(__builtin_bitreverse64)
    return __builtin_bitreverse64(v) >> (64 - m);
#else
    uint64_t r = 0ULL;
    for (int i = 0; i < m; ++i) {
        r |= ((v >> i) & 1ULL) << (m - 1 - i);
    }
    return r;
#endif
}

static inline uint64_t mtess_fold_in(uint64_t v, int m) {
    uint64_t msk = mtess_mask(m);
    while (v >> m) {
        v = (v >> m) ^ (v & msk);
    }
    return v & msk;
}

/* Classify mirror-pair disagreement inside width m:
 *   0 = palindrome, 1 = unique mirror pair, 2 = >= 2 pairs disagree. */
static inline int mtess_mirror_class(uint64_t v, int m, int *first_pair) {
    int half = m >> 1;
    uint64_t d = (v ^ mtess_mirror(v, m)) & mtess_mask(half);
    if (d == 0ULL) {
        if (first_pair) *first_pair = -1;
        return 0;
    }
    int fp = __builtin_ctzll(d);
    if (first_pair) *first_pair = fp;
    return ((d & (d - 1ULL)) == 0ULL) ? 1 : 2;
}

/* Stream fingerprint over raw bytes (exact algebraic composition law holds). */
static inline uint64_t mtess_fold_bytes(const uint8_t *buf, size_t n, int w) {
    uint64_t acc = 0ULL;
    for (size_t i = 0u; i < n; ++i) {
        acc = mtess_rotl1(acc, w) ^ mtess_fold_in((uint64_t)buf[i], w);
    }
    return acc;
}

/* Exact associative composition: F(a || b) = rotl_w(F(a), |b|) ^ F(b). */
static inline uint64_t mtess_compose(uint64_t f_a, uint64_t f_b, uint64_t len_b, int w) {
    return mtess_rotl_k(f_a, len_b, w) ^ (f_b & mtess_mask(w));
}

typedef struct {
    int m;
    size_t n_in;
    size_t n_ep;
    uint64_t *cw;
    uint8_t *tag;
    size_t *end;
    uint64_t tail;
} mtess_level_t;

/* Sieve one level of byte/word stream into emergent content-defined epochs. */
static inline size_t mtess_sieve_bytes(
    const uint8_t *in_bytes,
    size_t n,
    int m,
    uint64_t *out_cw,
    uint8_t *out_tag,
    size_t *out_end,
    uint64_t *out_tail
) {
    uint64_t acc = 0ULL;
    size_t n_ep = 0u;
    for (size_t i = 0u; i < n; ++i) {
        acc = mtess_rotl1(acc, m) ^ mtess_fold_in((uint64_t)in_bytes[i], m);
        int fp = -1;
        int dc = mtess_mirror_class(acc, m, &fp);
        if (dc == 1) {
            out_cw[n_ep] = acc;
            out_tag[n_ep] = (uint8_t)fp;
            out_end[n_ep] = i + 1u;
            n_ep++;
            acc = 0ULL;
        } else if (dc == 0 && acc != 0ULL) {
            out_cw[n_ep] = acc;
            out_tag[n_ep] = 0xFEu;
            out_end[n_ep] = i + 1u;
            n_ep++;
            acc = 0ULL;
        }
    }
    if (out_tail) *out_tail = acc;
    return n_ep;
}

static inline size_t mtess_sieve_u64(
    const uint64_t *in_vals,
    size_t n,
    int m,
    uint64_t *out_cw,
    uint8_t *out_tag,
    size_t *out_end,
    uint64_t *out_tail
) {
    uint64_t acc = 0ULL;
    size_t n_ep = 0u;
    for (size_t i = 0u; i < n; ++i) {
        acc = mtess_rotl1(acc, m) ^ mtess_fold_in(in_vals[i], m);
        int fp = -1;
        int dc = mtess_mirror_class(acc, m, &fp);
        if (dc == 1) {
            out_cw[n_ep] = acc;
            out_tag[n_ep] = (uint8_t)fp;
            out_end[n_ep] = i + 1u;
            n_ep++;
            acc = 0ULL;
        } else if (dc == 0 && acc != 0ULL) {
            out_cw[n_ep] = acc;
            out_tag[n_ep] = 0xFEu;
            out_end[n_ep] = i + 1u;
            n_ep++;
            acc = 0ULL;
        }
    }
    if (out_tail) *out_tail = acc;
    return n_ep;
}

static inline void mtess_ascent_deltas(const uint64_t *cw, size_t n_ep, int m, uint64_t *out_nxt) {
    uint64_t prev_m = 0ULL;
    for (size_t j = 0u; j < n_ep; ++j) {
        uint64_t c = cw[j];
        out_nxt[j] = c ^ prev_m;
        prev_m = mtess_mirror(c, m);
    }
}

/* Compare records made with matching widths. At one level report the
 * first different closed span, or n_ep for a difference in the remaining
 * suffix (including an insertion at an empty suffix). The half-open bounds
 * refer to clean. A stacked search may skip earlier differences.
 * -1 means no difference found in the records examined. Compare the bytes
 * directly when equality is required. */
static inline int64_t mtess_localize(
    const mtess_level_t *clean,
    int ncl,
    const mtess_level_t *pert,
    int npl,
    size_t *cmp_count,
    size_t *lo_out,
    size_t *hi_out
) {
    size_t cmps = 0u, lo = 0u;
    for (int l = ncl - 1; l >= 0; --l) {
        const mtess_level_t *C = &clean[l];
        const mtess_level_t *P = (l < npl) ? &pert[l] : NULL;
        size_t nmin = P ? (C->n_ep < P->n_ep ? C->n_ep : P->n_ep) : 0u;
        int64_t found = -1;
        for (size_t j = lo; j < nmin; ++j) {
            cmps++;
            if (C->cw[j] != P->cw[j] || C->end[j] != P->end[j]) {
                found = (int64_t)j;
                break;
            }
        }
        if (found < 0 && (!P || C->n_ep != P->n_ep) && nmin >= lo) {
            found = (int64_t)nmin;
        }
        if (found >= 0 && (size_t)found < C->n_ep) {
            if (l == 0) {
                if (cmp_count) *cmp_count = cmps;
                if (lo_out) *lo_out = (found > 0) ? C->end[found - 1] : 0u;
                if (hi_out) *hi_out = C->end[found];
                return found;
            }
            lo = (found > 0) ? C->end[found - 1] : 0u;
        } else {
            cmps++;
            /* The other stream can close a span where this one has
             * only a tail. Even equal tail values can cover different lengths. */
            if (P && (C->tail != P->tail || C->n_ep != P->n_ep ||
                      C->n_in != P->n_in)) {
                if (l == 0) {
                    if (cmp_count) *cmp_count = cmps;
                    if (lo_out) *lo_out = C->n_ep ? C->end[C->n_ep - 1] : 0u;
                    if (hi_out) *hi_out = C->n_in;
                    return (int64_t)C->n_ep;
                }
                lo = C->n_ep ? C->end[C->n_ep - 1] : 0u;
            } else if (l == 0) {
                if (cmp_count) *cmp_count = cmps;
                if (lo_out) *lo_out = 0u;
                if (hi_out) *hi_out = C->n_in;
                return -1;
            }
        }
    }
    if (cmp_count) *cmp_count = cmps;
    if (lo_out) *lo_out = 0u;
    if (hi_out) *hi_out = 0u;
    return -1;
}

#ifdef __cplusplus
}
#endif

#endif /* MERSENNE_TESS_H */
