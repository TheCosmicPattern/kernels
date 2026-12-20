/*
 * exact_dot_f40.h — integer BF16 x F40 dot product with one final rounding
 *
 * Overview:
 *   Computes the exact round-half-even 40-bit-significand floating-point dot product
 *   of a bfloat16 weight row W[0..K-1] against an exact 40-bit-significand input
 *   vector X[0..K-1] using ONLY unsigned integer shifts, additions, and bitwise ops:
 *     - No floating-point variables or source-level value multiplication
 *       (instruction selection depends on the compiler)
 *     - 0.0 summation-order drift across all K! column permutations
 *     - Recovers catastrophic cancellation (e.g., x = (1, 1, 2^-41), w = (1, -1, 1)
 *       yields exact 2^-41 instead of 0.0)
 *     - Certified integer early-exit guard skips Stage 2+ whenever no unconsumed
 *       residual can cross any half-ULP round-half-even boundary
 *     - For rows wider than the compact accumulator, retains all significant
 *       product bits through cancellation and the final nearest-even round
 *
 * Exact F40 Representation (stored purely in uint64_t[2]):
 *   m   = f[0] : 40-bit normalized significand in [2^39, 2^40 - 1], or 0 for zero
 *   xw  = f[1] : bit 63 = sign (0 = +, 1 = -); bits [15:0] = biased exponent e
 *                Value = (-1)^sign * m * 2^(e - BIAS - 39),  BIAS = 1024
 *                (so 1.0 has m = 1ULL << 39, e = 1024; 2^-41 has m = 1ULL << 39, e = 983)
 *   Arrays must be valid, significands normalized, and intermediate/result
 *   exponents representable. The checked API validates length, BF16 finiteness
 *   and stage completion; it does not validate arbitrary hand-built F40 values.
 *   See docs/exact_dot_f40.md for the exercised families and conversion limits.
 *
 * License: Apache-2.0
 * Dependencies: <stddef.h>, <stdint.h> only (freestanding C99, zero libc calls).
 */
#ifndef EXACT_DOT_F40_H
#define EXACT_DOT_F40_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define EXACT_F40_BIAS       1024u
#define EXACT_F40_EXP_MASK   0xFFFFu
#define EXACT_DOT_MAX_K      1536u
/* A stage consumes every input bit within 40 binary places of the largest
 * exponent still outstanding, so that exponent falls by at least 40 per stage
 * and a 16-bit exponent field is spent in fewer than 1640 stages. Until
 * 2026-12-01 this limit was 8. A row whose inputs sat in nine or more
 * separated exponent clusters, with an exact rounding tie above them, then
 * returned a result rounded the wrong way and nothing said so; the row is in
 * examples/exact_dot_example.c. Ordinary rows are unaffected: the certified
 * early exit still ends them after one or two stages. */
#define EXACT_DOT_MAX_STAGES 1640u

typedef struct {
    uint64_t m;  /* 40-bit normalized significand [2^39 .. 2^40 - 1], or 0 */
    uint64_t xw; /* bit 63 = sign, low 16 bits = biased exponent (bias 1024) */
} exact_f40_t;

typedef struct {
    uint64_t lo;
    uint64_t hi;
    uint64_t y;      /* unit exponent of LSB of (lo, hi) in BIAS-1024 frame */
    uint64_t sgn;    /* 0 = positive, 1 = negative */
    uint64_t tail;   /* 0 = exact, 1 = strictly above (+eps), 2 = strictly below (-eps) */
    uint64_t valid;  /* 1 iff nonzero magnitude is held */
} exact_xacc_t;

typedef struct {
    uint64_t col_lut[EXACT_DOT_MAX_K * 128u];
    uint64_t col_face[EXACT_DOT_MAX_K];
    uint64_t bk[1024]; /* 2 sign faces x 256 BF16 exponents x 2 CSA words (S, C) */
    exact_f40_t r_buf0[EXACT_DOT_MAX_K];
    exact_f40_t r_buf1[EXACT_DOT_MAX_K];
    uint64_t q_aligned[EXACT_DOT_MAX_K];
    uint64_t q_sgn[EXACT_DOT_MAX_K];
} exact_dot_scratch_t;

/* Pure shift-only 1-based top set bit position in 64-bit word (0 if v == 0). */
static inline uint64_t exact_pos64(uint64_t v) {
    uint64_t r = 0u;
    if (v >> 32) { r += 32u; v >>= 32; }
    if (v >> 16) { r += 16u; v >>= 16; }
    if (v >> 8)  { r += 8u;  v >>= 8;  }
    if (v >> 4)  { r += 4u;  v >>= 4;  }
    if (v >> 2)  { r += 2u;  v >>= 2;  }
    if (v >> 1)  { r += 1u;  v >>= 1;  }
    return r + (v & 1u);
}

static inline uint64_t exact_pos128(uint64_t lo, uint64_t hi) {
    return hi ? (64u + exact_pos64(hi)) : exact_pos64(lo);
}

/* 128-bit unsigned addition: out = a + b */
static inline void exact_add128(uint64_t out[2], uint64_t alo, uint64_t ahi, uint64_t blo, uint64_t bhi) {
    uint64_t s = alo + blo;
    uint64_t c = (s < alo) ? 1u : 0u;
    out[0] = s;
    out[1] = ahi + bhi + c;
}

/* 128-bit unsigned subtraction (assumes a >= b): out = a - b */
static inline void exact_sub128(uint64_t out[2], uint64_t alo, uint64_t ahi, uint64_t blo, uint64_t bhi) {
    uint64_t b = (alo < blo) ? 1u : 0u;
    out[0] = alo - blo;
    out[1] = ahi - bhi - b;
}

/* Signed meet of positive face A and negative face D: |A - D| in out, returns sign (1 iff D > A). */
static inline uint64_t exact_meet128(uint64_t out[2], uint64_t alo, uint64_t ahi, uint64_t dlo, uint64_t dhi) {
    if (ahi > dhi || (ahi == dhi && alo >= dlo)) {
        exact_sub128(out, alo, ahi, dlo, dhi);
        return 0u;
    } else {
        exact_sub128(out, dlo, dhi, alo, ahi);
        return 1u;
    }
}

static inline void exact_shl128(uint64_t out[2], uint64_t lo, uint64_t hi, uint64_t sh) {
    if (sh == 0u) { out[0] = lo; out[1] = hi; return; }
    if (sh >= 128u) { out[0] = 0u; out[1] = 0u; return; }
    if (sh >= 64u) { out[0] = 0u; out[1] = lo << (sh - 64u); return; }
    out[0] = lo << sh;
    out[1] = (hi << sh) | (lo >> (64u - sh));
}

static inline void exact_shr128(uint64_t out[2], uint64_t lo, uint64_t hi, uint64_t sh) {
    if (sh == 0u) { out[0] = lo; out[1] = hi; return; }
    if (sh >= 128u) { out[0] = 0u; out[1] = 0u; return; }
    if (sh >= 64u) { out[0] = hi >> (sh - 64u); out[1] = 0u; return; }
    out[0] = (lo >> sh) | (hi << (64u - sh));
    out[1] = hi >> sh;
}

/* Convert raw IEEE-754 float32 bits (as uint32_t — zero FPU!) into exact_f40_t. */
static inline exact_f40_t exact_f40_from_f32_bits(uint32_t bits) {
    exact_f40_t out = { 0u, 0u };
    uint64_t s = (uint64_t)(bits >> 31);
    uint64_t e = (uint64_t)((bits >> 23) & 0xFFu);
    uint64_t f = (uint64_t)(bits & 0x7FFFFFu);
    if (e == 0u && f == 0u) return out;
    if (e == 0u) {
        /* Subnormal float32: f * 2^(-149) */
        uint64_t p = exact_pos64(f);
        uint64_t sh = 40u - p;
        out.m = f << sh;
        uint64_t exp_val = (uint64_t)(EXACT_F40_BIAS - 126u) - (24u - p);
        out.xw = (exp_val & EXACT_F40_EXP_MASK) | (s << 63);
        return out;
    }
    uint64_t sig24 = (1ULL << 23) | f;
    out.m = sig24 << 16; /* 24 bits -> 40 bits normalized */
    uint64_t exp_val = (e + (uint64_t)(EXACT_F40_BIAS - 127u));
    out.xw = (exp_val & EXACT_F40_EXP_MASK) | (s << 63);
    return out;
}

/* Convert exact_f40_t back to IEEE-754 float64 bits (pure integer, zero FPU!) for verification. */
static inline uint64_t exact_f40_to_f64_bits(exact_f40_t f) {
    if (f.m == 0u) return 0u;
    uint64_t s = f.xw >> 63;
    uint64_t e40 = f.xw & EXACT_F40_EXP_MASK;
    /* f.m in [2^39, 2^40 - 1]: drop implicit bit 39, shift remaining 39 bits to bits [51:13] */
    uint64_t frac52 = (f.m & ((1ULL << 39) - 1u)) << 13;
    uint64_t e64 = e40 + (1023u - EXACT_F40_BIAS);
    return (s << 63) | ((e64 & 0x7FFu) << 52) | frac52;
}

/* Build 128-entry multiply-free mantissa table for one column's aligned integer q:
 *   lut[m] = (128 + m) * q  for all 7-bit BF16 mantissas m in 0..127 (pure additions!). */
static inline void exact_col_build(uint64_t lut[128], uint64_t q) {
    uint64_t base = q << 7;
    uint64_t cur = base;
    for (size_t m = 0u; m < 128u; ++m) {
        lut[m] = cur;
        cur += q;
    }
}

/* Split-exact decomposition of X[0..K-1] at exponent E:
 *   X[j] = (-1)^s_j * Q[j] * 2^(E - BIAS - 39) + R[j]
 * with zero discarded bits (exp(R[j]) <= E - 40). Returns max exponent of R. */
static inline uint64_t exact_split_vec(
    const exact_f40_t *X,
    size_t K,
    uint64_t E,
    uint64_t *Q,
    uint64_t *Qsgn,
    exact_f40_t *R,
    size_t *out_nz_r
) {
    uint64_t max_er = 0u;
    size_t nz_r = 0u;
    for (size_t j = 0u; j < K; ++j) {
        uint64_t m = X[j].m;
        uint64_t xw = X[j].xw;
        uint64_t ex = xw & EXACT_F40_EXP_MASK;
        uint64_t sg = xw >> 63;
        Qsgn[j] = sg;
        if (m == 0u) {
            Q[j] = 0u;
            R[j].m = 0u;
            R[j].xw = 0u;
            continue;
        }
        uint64_t d = E - ex;
        if (d < 40u) {
            uint64_t q = m >> d;
            uint64_t rem = m ^ (q << d);
            Q[j] = q;
            if (rem != 0u) {
                uint64_t p = exact_pos64(rem);
                uint64_t sh = 40u - p;
                uint64_t rex = ex - sh;
                R[j].m = rem << sh;
                R[j].xw = (rex & EXACT_F40_EXP_MASK) | (sg << 63);
                if (rex > max_er) max_er = rex;
                nz_r++;
            } else {
                R[j].m = 0u;
                R[j].xw = 0u;
            }
        } else {
            /* Entire term falls below 2^(E - 39): preserve intact in residual channel */
            Q[j] = 0u;
            R[j].m = m;
            R[j].xw = xw;
            if (ex > max_er) max_er = ex;
            nz_r++;
        }
    }
    *out_nz_r = nz_r;
    return max_er;
}

/* Exact carry-save row contraction over BF16 weights W[0..K-1] into 512-bucket plane.
 * Accumulates across all [min_w_exp .. max_w_exp] in non-overlapping <=60-exponent Horner
 * windows so 128-bit pos/neg faces NEVER overflow even on full 256-octave weight spans.
 * Uses pure CSA additions (0 multiplies, 0 floats, 0 order dependence). */
static inline void exact_xacc_add(exact_xacc_t *A, uint64_t t_lo, uint64_t t_hi, uint64_t t_sgn, uint64_t t_y);

static inline void exact_row_scan_and_accum(
    exact_xacc_t *A,
    const uint16_t *W,
    size_t K,
    const uint64_t *col_lut,
    const uint64_t *col_face,
    const uint64_t *q_aligned,
    uint64_t bk[1024],
    uint64_t min_w_exp,
    uint64_t max_w_exp,
    uint64_t max_e
) {
    for (size_t j = 0u; j < K; ++j) {
        uint32_t w = (uint32_t)W[j];
        if ((w & 0x7FFFu) == 0u) continue; /* exact +/-0.0 BF16 */
        uint32_t mant7 = w & 0x7Fu;
        uint32_t exp8 = (w >> 7) & 0xFFu;
        uint64_t term = col_lut[(j << 7) | (size_t)mant7];
        if (exp8 == 0u) {
            /* Subnormal BF16: mant7 * 2^(-133) = (2 * mant7) * 2^(-134) */
            term = (term - (q_aligned[j] << 7)) << 1;
        }
        uint32_t face = ((w >> 15) ^ (uint32_t)col_face[j]) & 1u;
        size_t bidx = ((size_t)(face << 8) | (size_t)exp8) << 1;
        uint64_t s = bk[bidx];
        uint64_t c = bk[bidx | 1u];
        uint64_t x = s ^ c;
        bk[bidx]      = x ^ term;
        bk[bidx | 1u] = ((s & c) | (term & x)) << 1;
    }

    /* Sweep [min_w_exp .. max_w_exp] top-down in <=60-exponent Horner windows.
     * For real BF16 weights (span <= 31), this executes a SINGLE narrow window (<=32 steps). */
    size_t win_hi = (size_t)max_w_exp;
    while (1) {
        size_t win_lo = (win_hi >= (size_t)min_w_exp + 59u) ? (win_hi - 59u) : (size_t)min_w_exp;
        uint64_t pos[2] = { 0u, 0u };
        uint64_t neg[2] = { 0u, 0u };
        for (size_t e = win_hi + 1u; e > win_lo; --e) {
            size_t idx = e - 1u;
            pos[1] = (pos[1] << 1) | (pos[0] >> 63);
            pos[0] <<= 1;
            neg[1] = (neg[1] << 1) | (neg[0] >> 63);
            neg[0] <<= 1;

            size_t p_idx = idx << 1;
            size_t n_idx = (256u + idx) << 1;
            uint64_t ps = bk[p_idx], pc = bk[p_idx | 1u];
            uint64_t ns = bk[n_idx], nc = bk[n_idx | 1u];
            bk[p_idx] = 0u; bk[p_idx | 1u] = 0u;
            bk[n_idx] = 0u; bk[n_idx | 1u] = 0u;

            if (ps) exact_add128(pos, pos[0], pos[1], ps, 0u);
            if (pc) exact_add128(pos, pos[0], pos[1], pc, 0u);
            if (ns) exact_add128(neg, neg[0], neg[1], ns, 0u);
            if (nc) exact_add128(neg, neg[0], neg[1], nc, 0u);
        }
        uint64_t mag[2];
        uint64_t sgn = exact_meet128(mag, pos[0], pos[1], neg[0], neg[1]);
        if ((mag[0] | mag[1]) != 0u) {
            /* Bucket win_lo has unit 2^(win_lo - 134); Q has unit 2^(max_e - BIAS - 39)
             * -> total LSB exponent in BIAS frame = max_e - 173 + win_lo. */
            uint64_t y_win = max_e - 173u + (uint64_t)win_lo;
            exact_xacc_add(A, mag[0], mag[1], sgn, y_win);
        }
        if (win_lo == (size_t)min_w_exp) break;
        win_hi = win_lo - 1u;
    }
}

/* Left-justify accumulator so top bit sits at bit 124 (leaving 4 bits carry headroom). */
static inline void exact_xacc_leftjust(exact_xacc_t *A) {
    if (!A->valid || (A->lo | A->hi) == 0u) {
        A->valid = 0u; A->lo = 0u; A->hi = 0u; A->tail = 0u;
        return;
    }
    uint64_t p = exact_pos128(A->lo, A->hi);
    if (p < 124u) {
        uint64_t sh = 124u - p;
        uint64_t t[2];
        exact_shl128(t, A->lo, A->hi, sh);
        A->lo = t[0]; A->hi = t[1];
        A->y -= sh;
    } else if (p > 124u) {
        uint64_t sh = p - 124u;
        uint64_t t[2], back[2];
        exact_shr128(t, A->lo, A->hi, sh);
        exact_shl128(back, t[0], t[1], sh);
        if (((back[0] ^ A->lo) | (back[1] ^ A->hi)) != 0u) A->tail = 1u;
        A->lo = t[0]; A->hi = t[1];
        A->y += sh;
    }
}

/* Accumulate stage/window contribution (-1)^t_sgn * (t_lo, t_hi) * 2^(t_y - BIAS) into A. */
static inline void exact_xacc_add(exact_xacc_t *A, uint64_t t_lo, uint64_t t_hi, uint64_t t_sgn, uint64_t t_y) {
    if ((t_lo | t_hi) == 0u) return;
    if (!A->valid) {
        A->lo = t_lo; A->hi = t_hi; A->y = t_y; A->sgn = t_sgn; A->tail = 0u; A->valid = 1u;
        exact_xacc_leftjust(A);
        return;
    }

    uint64_t top_a = A->y + exact_pos128(A->lo, A->hi);
    uint64_t top_t = t_y + exact_pos128(t_lo, t_hi);
    uint64_t top_max = (top_a > top_t) ? top_a : top_t;
    uint64_t y_common = (top_max > 124u) ? (top_max - 124u) : 0u;

    uint64_t a_al[2] = { A->lo, A->hi };
    uint64_t a_tail = A->tail;
    if (A->y > y_common) {
        exact_shl128(a_al, A->lo, A->hi, A->y - y_common);
    } else if (y_common > A->y) {
        uint64_t d = y_common - A->y;
        uint64_t back[2];
        exact_shr128(a_al, A->lo, A->hi, d);
        exact_shl128(back, a_al[0], a_al[1], d);
        if (d >= 128u || ((back[0] ^ A->lo) | (back[1] ^ A->hi)) != 0u) a_tail = 1u;
    }

    uint64_t t_al[2] = { t_lo, t_hi };
    uint64_t t_tail = 0u;
    if (t_y > y_common) {
        exact_shl128(t_al, t_lo, t_hi, t_y - y_common);
    } else if (y_common > t_y) {
        uint64_t d = y_common - t_y;
        uint64_t back[2];
        exact_shr128(t_al, t_lo, t_hi, d);
        exact_shl128(back, t_al[0], t_al[1], d);
        if (d >= 128u || ((back[0] ^ t_lo) | (back[1] ^ t_hi)) != 0u) t_tail = 1u;
    }

    A->y = y_common;
    if (A->sgn == t_sgn) {
        uint64_t s[2];
        exact_add128(s, a_al[0], a_al[1], t_al[0], t_al[1]);
        A->lo = s[0]; A->hi = s[1];
        if (a_tail == 1u || t_tail == 1u) A->tail = 1u;
        else A->tail = a_tail;
    } else {
        uint64_t r[2];
        uint64_t flip = exact_meet128(r, a_al[0], a_al[1], t_al[0], t_al[1]);
        if (flip) {
            A->lo = r[0]; A->hi = r[1]; A->sgn = t_sgn;
            if (t_tail == 1u && a_tail == 0u) A->tail = 1u;
            else if (a_tail == 1u && t_tail == 0u) A->tail = 2u;
            else A->tail = t_tail;
        } else if ((r[0] | r[1]) == 0u) {
            A->valid = 0u; A->lo = 0u; A->hi = 0u; A->tail = 0u;
            return;
        } else {
            A->lo = r[0]; A->hi = r[1];
            if (t_tail == 1u && a_tail == 0u) A->tail = 2u;
            else A->tail = a_tail;
        }
    }
    exact_xacc_leftjust(A);
}

/* Certified zero-float rounding guard: returns 1 iff no remaining residual of max exponent
 * E_next with nz_r nonzero entries (against BF16 weights with max_w_exp) can flip any bit
 * of the final round-half-even F40 result. */
static inline int exact_xacc_certified_closed(
    const exact_xacc_t *A,
    uint64_t E_next,
    size_t nz_r,
    uint64_t max_w_exp
) {
    if (nz_r == 0u) return 1;
    if (!A->valid) return 0;
    uint64_t p = exact_pos128(A->lo, A->hi);
    if (p <= 41u) return 0;

    /* |W @ R_next| < nz_r * 2^(max_w_exp - 127 + 1) * 2^(E_next - BIAS + 1)
     *              <= 2^(pos(nz_r) + (max_w_exp - 127) + E_next - BIAS + 2) */
    uint64_t w_headroom = (max_w_exp >= 127u) ? (max_w_exp - 127u + 2u) : 2u;
    uint64_t b_exp = E_next + w_headroom + exact_pos64((uint64_t)nz_r);
    uint64_t half_pos = A->y + p - 41u;
    if (b_exp >= half_pos) return 0;

    uint64_t gap = half_pos - b_exp;
    if (gap <= 2u) return 0;

    uint64_t r_bits = p - 40u;
    uint64_t u;
    if (r_bits > 63u) {
        uint64_t t[2];
        exact_shr128(t, A->lo, A->hi, r_bits - 63u);
        u = t[0] & ((1ULL << 63) - 1u);
    } else {
        u = (A->lo << (63u - r_bits)) & ((1ULL << 63) - 1u);
    }
    uint64_t half62 = 1ULL << 62;
    uint64_t margin = (gap < 60u) ? (1ULL << (62u - gap)) : (1ULL << 2);
    uint64_t pad = margin + 4u;
    uint64_t d_half = (u < half62) ? (half62 - u) : (u - half62);
    if (d_half <= pad) return 0;
    if (u <= pad) return 0;
    if (((1ULL << 63) - u) <= pad) return 0;
    return 1;
}

/* Final round-half-even of exact_xacc_t into exact_f40_t honoring infinitesimal tail trit. */
static inline exact_f40_t exact_xacc_to_f40(const exact_xacc_t *A) {
    exact_f40_t out = { 0u, 0u };
    if (!A->valid || (A->lo | A->hi) == 0u) return out;

    uint64_t lo = A->lo, hi = A->hi, y = A->y, sgn = A->sgn;
    uint64_t extra_st = 0u;
    if (A->tail == 1u) {
        extra_st = 1u;
    } else if (A->tail == 2u) {
        uint64_t dec[2];
        exact_sub128(dec, lo, hi, 1u, 0u);
        lo = dec[0]; hi = dec[1];
        extra_st = 1u;
    }
    uint64_t p = exact_pos128(lo, hi);
    uint64_t q;
    if (p > 40u) {
        uint64_t r1 = p - 41u;
        uint64_t t[2], back[2];
        exact_shr128(t, lo, hi, r1);
        exact_shl128(back, t[0], t[1], r1);
        uint64_t st = ((((back[0] ^ lo) | (back[1] ^ hi)) != 0u) ? 1u : 0u) | extra_st;
        uint64_t rb = t[0] & 1u;
        q = t[0] >> 1;
        q += (rb & (st | (q & 1u)));
        if (q >> 40) { q >>= 1; p += 1u; }
    } else {
        q = lo << (40u - p);
    }
    out.m = q;
    out.xw = ((y + p - 1u) & EXACT_F40_EXP_MASK) | (sgn << 63);
    return out;
}

/* Add a word and propagate its carry. The product and row-length bounds
 * used by exact_wide_dot leave room for every carry in either sign face. */
static inline void exact_add_limb(uint64_t *face, size_t i, uint64_t word) {
    while (word) {
        uint64_t sum = face[i] + word;
        word = (sum < word);
        face[i++] = sum;
    }
}

/* Replay the original products at their common lowest unit. A product has
 * at most 48 bits (40 input, 8 weight). Each face sums at most K products.
 * Even the entire 16-bit F40 exponent range needs fewer than 1,030 limbs
 * per face; the caller's existing column table has 196,608 words. */
static inline exact_f40_t exact_wide_dot(const uint16_t *W, const exact_f40_t *X,
                                         size_t K, uint64_t low, uint64_t span_bits,
                                         uint64_t *words) {
    size_t n = (size_t)((span_bits + 63u) >> 6);
    uint64_t *pos = words, *neg = words + n;
    for (size_t i = 0; i < n; ++i) pos[i] = neg[i] = 0u;
    for (size_t j = 0; j < K; ++j) {
        if (!X[j].m || !(W[j] & 0x7fffu)) continue;
        uint64_t we = (W[j] >> 7) & 255u;
        unsigned mant = (W[j] & 127u) | (we ? 128u : 0u);
        uint64_t product = 0u, term = X[j].m;
        for (; mant; mant >>= 1, term <<= 1)
            if (mant & 1u) product += term;
        uint64_t bit = (X[j].xw & EXACT_F40_EXP_MASK) + (we ? we : 1u) - low;
        uint64_t *face = ((W[j] >> 15) ^ (X[j].xw >> 63)) ? neg : pos;
        unsigned shift = (unsigned)(bit & 63u);
        size_t i = (size_t)(bit >> 6);
        exact_add_limb(face, i, product << shift);
        if (shift) exact_add_limb(face, i + 1u, product >> (64u - shift));
    }
    while (n && pos[n - 1] == neg[n - 1]) --n;
    if (!n) {
        exact_f40_t zero = {0u, 0u};
        return zero;
    }
    uint64_t sign = pos[n - 1] < neg[n - 1];
    uint64_t *larger = sign ? neg : pos, *smaller = sign ? pos : neg;
    uint64_t borrow = 0u;
    for (size_t i = 0; i < n; ++i) {
        uint64_t a = larger[i], b = smaller[i];
        larger[i] = a - b - borrow;
        borrow = a < b || (a == b && borrow);
    }
    while (n > 1 && !larger[n - 1]) --n;
    size_t skip = n > 2 ? n - 2 : 0;
    uint64_t sticky = 0u;
    for (size_t i = 0; i < skip; ++i) sticky |= larger[i];
    /* low - 173 is the product unit in the biased exponent frame.
     * The two top limbs retain at least 65 bits whenever any were skipped. */
    exact_xacc_t result = {larger[skip], n > 1 ? larger[n - 1] : 0u,
                           low - 173u + ((uint64_t)skip << 6), sign, sticky != 0u, 1u};
    return exact_xacc_to_f40(&result);
}

/* Complete zero-float, zero-multiply, permutation-invariant exact dot product W . X.
 * Writes number of stages actually executed into *out_stages (if non-NULL). */
static inline exact_f40_t exact_dot_bf16_f40(
    const uint16_t *W,
    const exact_f40_t *X,
    size_t K,
    exact_dot_scratch_t *S,
    size_t *out_stages
) {
    /* A longer row is SHORTENED here, and this function has no way to say so.
     * Use exact_dot_bf16_f40_checked() below, which refuses it instead. */
    if (K > EXACT_DOT_MAX_K) K = EXACT_DOT_MAX_K;
    uint64_t max_e = 0u, max_w_exp = 0u, min_w_exp = 255u;
    size_t nz = 0u;
    uint64_t low = UINT64_MAX, high = 0u;

    for (size_t j = 0u; j < K; ++j) {
        if ((W[j] & 0x7FFFu) != 0u) {
            uint64_t we = (uint64_t)((W[j] >> 7) & 0xFFu);
            if (we > max_w_exp) max_w_exp = we;
            if (we < min_w_exp) min_w_exp = we;
            if (X[j].m) {
                uint64_t unit = (X[j].xw & EXACT_F40_EXP_MASK) + (we ? we : 1u);
                if (unit < low) low = unit;
                if (unit > high) high = unit;
            }
        }
        S->r_buf0[j] = X[j];
        if (X[j].m != 0u) {
            uint64_t ex = X[j].xw & EXACT_F40_EXP_MASK;
            if (ex > max_e) max_e = ex;
            nz++;
        }
    }
    if (low == UINT64_MAX) {
        if (out_stages) *out_stages = 0u;
        exact_f40_t z = { 0u, 0u };
        return z;
    }
    uint64_t span_bits = high - low + 48u + exact_pos64((uint64_t)(K - 1u));
    exact_f40_t wide_result = {0u, 0u};
    int use_limbs = span_bits > 124u || low < 336u;
    if (use_limbs) {
        /* Keep the rounded result before staging reuses the residual buffers.
         * Callers may have put the input in one of those buffers. */
        wide_result = exact_wide_dot(W, X, K, low, span_bits, S->col_lut);
    }
    /* Very low manually supplied exponents can put the staged alignment
     * unit below the unsigned exponent frame. Work in relative limbs there. */
    if (low < 336u) {
        if (out_stages) *out_stages = 0u;
        return wide_result;
    }
    for (size_t e = (size_t)min_w_exp; e <= (size_t)max_w_exp; ++e) {
        S->bk[e << 1] = 0u;
        S->bk[(e << 1) | 1u] = 0u;
        S->bk[(256u + e) << 1] = 0u;
        S->bk[((256u + e) << 1) | 1u] = 0u;
    }

    exact_xacc_t A = { 0u, 0u, 0u, 0u, 0u, 0u };
    size_t stage = 0u, cur = 0u;

    while (nz > 0u && stage < EXACT_DOT_MAX_STAGES) {
        exact_f40_t *buf_cur = cur ? S->r_buf1 : S->r_buf0;
        exact_f40_t *buf_nxt = cur ? S->r_buf0 : S->r_buf1;
        size_t nz_next = 0u;
        uint64_t max_e_next = exact_split_vec(buf_cur, K, max_e, S->q_aligned, S->q_sgn, buf_nxt, &nz_next);

        for (size_t c = 0u; c < K; ++c) {
            exact_col_build(&S->col_lut[c << 7], S->q_aligned[c]);
            S->col_face[c] = S->q_sgn[c];
        }
        exact_row_scan_and_accum(
            &A, W, K, S->col_lut, S->col_face, S->q_aligned,
            S->bk, min_w_exp, max_w_exp, max_e
        );
        stage++;

        if (exact_xacc_certified_closed(&A, max_e_next, nz_next, max_w_exp)) {
            break;
        }
        cur ^= 1u;
        max_e = max_e_next;
        nz = nz_next;
    }
    if (out_stages) *out_stages = stage;
    /* The compact accumulator keeps 124 significant bits. A directional
     * tail cannot recover its magnitude when a later window cancels the
     * retained word. Round the original products for wider envelopes. */
    if (use_limbs) return wide_result;
    return exact_xacc_to_f40(&A);
}

typedef enum {
    EXACT_DOT_OK               = 0,
    EXACT_DOT_ERR_INVALID_ARG  = 1,
    EXACT_DOT_ERR_ROW_TOO_LONG = 2, /* K > EXACT_DOT_MAX_K: nothing is computed              */
    EXACT_DOT_ERR_NONFINITE    = 3, /* a bfloat16 infinity or NaN among the weights           */
    EXACT_DOT_ERR_NOT_CLOSED   = 4  /* the stage limit was reached: the result is uncertified */
} exact_dot_status_t;

/* 1 iff raw float32 bits are a finite number. exact_f40_from_f32_bits() reads
 * an infinity or a NaN as an ordinary number, so test the bits first. */
static inline int exact_f32_bits_is_finite(uint32_t bits) {
    return ((bits >> 23) & 0xFFu) != 0xFFu;
}

/* The checked entry point: the same arithmetic as exact_dot_bf16_f40(), and
 * it refuses what that function accepts in silence. A row longer than
 * EXACT_DOT_MAX_K is not shortened; a bfloat16 infinity or NaN among the
 * weights is not read as a number; and a result is returned only when the
 * staging closed. On any error *out is left untouched. */
static inline exact_dot_status_t exact_dot_bf16_f40_checked(
    const uint16_t *W,
    const exact_f40_t *X,
    size_t K,
    exact_dot_scratch_t *S,
    exact_f40_t *out,
    size_t *out_stages
) {
    if (!W || !X || !S || !out) return EXACT_DOT_ERR_INVALID_ARG;
    if (K > EXACT_DOT_MAX_K) return EXACT_DOT_ERR_ROW_TOO_LONG;
    for (size_t j = 0u; j < K; ++j) {
        if (((W[j] >> 7) & 0xFFu) == 0xFFu) return EXACT_DOT_ERR_NONFINITE;
    }
    size_t stages = 0u;
    exact_f40_t r = exact_dot_bf16_f40(W, X, K, S, &stages);
    if (out_stages) *out_stages = stages;
    if (stages >= EXACT_DOT_MAX_STAGES) return EXACT_DOT_ERR_NOT_CLOSED;
    *out = r;
    return EXACT_DOT_OK;
}

#ifdef __cplusplus
}
#endif

#endif /* EXACT_DOT_F40_H */
