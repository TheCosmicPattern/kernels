/*
 * tier_gemv.h -- Multiply-on-demand, zero-float, exact rational-interval
 *                exponent-tier bfloat16 x float32 matrix-vector argmax (C99).
 *
 * Overview:
 *   Decomposes each bfloat16 weight and float32 input into an exact signed
 *   integer significand times a power of two:
 *     w = sw * 2^(E_w - 134),   |sw| <= 255,   E_w in [1..254]
 *     x = sx * 2^(E_x - 150),   |sx| <  2^24,  E_x in [1..254]
 *   Each product sw * sx sits at exact exponent tier t = E_w + E_x in [2..508].
 *   Rows are accumulated across descending tiers in a fixed-width 640-bit
 *   signed two's-complement integer accumulator. A full dot or merged sequence
 *   admits up to UINT64_MAX terms. An early winner need not have a full dot.
 *
 * Why it stops early without losing accuracy:
 *   After summing all tiers >= t_cur, every remaining unsummed non-zero cell
 *   in row r has tier <= rem_tmax[r] < t_cur and magnitude bounded by
 *   (255 * 2^24) * 2^(rem_tmax[r] - 284). Counting remaining unsummed non-zero
 *   entries rem_cnt[r] gives an airtight exact integer interval
 *     [acc[r] - bound[r], acc[r] + bound[r]]
 *   for every unpruned row without multiplying any remaining weights or inputs.
 *   As soon as best_lo > r_hi holds for row r, row r is pruned forever; once
 *   every rival row is pruned after at least `min_tiers` tiers, the winning row
 *   is mathematically certified without evaluating or multiplying any finer tier.
 *
 *   Near-tie failing twin safety: unlike fixed-slack or single-tier heuristics,
 *   whenever a runner-up's upper bound meets or exceeds the leader's lower bound,
 *   early exit refuses to fire and descends into finer tiers until separation
 *   or full tier exhaustion resolves the tie cleanly.
 *
 * Dependencies: <stddef.h>, <stdint.h> only (freestanding C99, zero libc calls).
 * License: Apache-2.0
 */
#ifndef TIER_GEMV_H
#define TIER_GEMV_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    TG_OK            = 0,
    TG_ERR_ARG       = 1,
    TG_ERR_NONFINITE = 2, /* bfloat16 or float32 Inf / NaN encountered */
    TG_ERR_COUNT     = 3  /* dot length exceeds UINT64_MAX */
} tg_status_t;

/* Exact 640-bit two's-complement signed integer (unit weight = 2^-282). */
typedef struct {
    uint64_t limbs[10];
} tg_i640_t;

typedef struct {
    size_t best_row;             /* argmax row index (lowest index on exact tie) */
    size_t tie_count;            /* number of rows achieving exact maximum at close */
    size_t tiers_evaluated;      /* number of distinct coarse tiers accumulated */
    size_t total_active_tiers;   /* total distinct non-zero tiers in W . x */
    uint64_t muls_performed;     /* integer sw * sx products computed in tiers run */
    uint64_t muls_full;          /* non-zero (w != 0 && x != 0) pairs across W . x */
    int certified_early;         /* 1 iff exited before exhausting all active tiers */
    int exact_tie;               /* 1 iff tie_count > 1 at termination */
} tg_stats_t;

static inline void tg_i640_zero(tg_i640_t *a) {
    for (int i = 0; i < 10; ++i) a->limbs[i] = 0ULL;
}

static inline void tg_i640_add_u128_at(tg_i640_t *acc, uint64_t u0, uint64_t u1, unsigned w) {
    if (w >= 10u) return;
    uint64_t carry = 0ULL;
    for (unsigned k = w; k < 10u; ++k) {
        uint64_t term = (k == w) ? u0 : ((k == w + 1u) ? u1 : 0ULL);
        if (k > w + 1u && carry == 0ULL) break;
        uint64_t s1 = acc->limbs[k] + term;
        uint64_t c1 = (s1 < term) ? 1ULL : 0ULL;
        uint64_t s2 = s1 + carry;
        uint64_t c2 = (s2 < carry) ? 1ULL : 0ULL;
        acc->limbs[k] = s2;
        carry = c1 | c2;
    }
}

static inline void tg_i640_sub_u128_at(tg_i640_t *acc, uint64_t u0, uint64_t u1, unsigned w) {
    if (w >= 10u) return;
    uint64_t borrow = 0ULL;
    for (unsigned k = w; k < 10u; ++k) {
        uint64_t term = (k == w) ? u0 : ((k == w + 1u) ? u1 : 0ULL);
        if (k > w + 1u && borrow == 0ULL) break;
        uint64_t old = acc->limbs[k];
        uint64_t d1 = old - term;
        uint64_t b1 = (old < term) ? 1ULL : 0ULL;
        uint64_t d2 = d1 - borrow;
        uint64_t b2 = (d1 < borrow) ? 1ULL : 0ULL;
        acc->limbs[k] = d2;
        borrow = b1 | b2;
    }
}

/* acc += val * 2^shift, where shift is in [0..506]. */
static inline void tg_i640_add_shifted(tg_i640_t *acc, int64_t val, unsigned shift) {
    if (val == 0) return;
    unsigned w = shift >> 6;
    unsigned b = shift & 63u;
    uint64_t mag = (val < 0) ? ((uint64_t)(-(val + 1)) + 1ULL) : (uint64_t)val;
    uint64_t u0 = (b == 0u) ? mag : (mag << b);
    uint64_t u1 = (b == 0u) ? 0ULL : (mag >> (64u - b));
    if (val > 0) tg_i640_add_u128_at(acc, u0, u1, w);
    else         tg_i640_sub_u128_at(acc, u0, u1, w);
}

/* Compute exact bound offset = rem_cnt * (255ULL << 24) * 2^(rem_tmax - 2). */
static inline void tg_i640_bound_pair(
    const tg_i640_t *acc,
    uint64_t rem_cnt,
    unsigned rem_tmax,
    tg_i640_t *out_lo,
    tg_i640_t *out_hi
) {
    *out_lo = *acc;
    *out_hi = *acc;
    if (rem_cnt == 0ULL || rem_tmax < 2u) return;

    /* Exact unsigned 64x32 -> 96-bit product rem_cnt * (255ULL << 24) */
    const uint64_t factor = 255ULL << 24;
    uint64_t c_lo = rem_cnt & 0xFFFFFFFFULL;
    uint64_t c_hi = rem_cnt >> 32;
    uint64_t p_lo = c_lo * factor;
    uint64_t p_mid = c_hi * factor;
    uint64_t p0 = p_lo + (p_mid << 32);
    uint64_t carry = (p0 < p_lo) ? 1ULL : 0ULL;
    uint64_t p1 = (p_mid >> 32) + carry;

    unsigned shift = rem_tmax - 2u;
    unsigned w = shift >> 6;
    unsigned b = shift & 63u;
    uint64_t s0 = (b == 0u) ? p0 : (p0 << b);
    uint64_t s1 = (b == 0u) ? p1 : ((p1 << b) | (p0 >> (64u - b)));
    uint64_t s2 = (b == 0u) ? 0ULL : (p1 >> (64u - b));

    tg_i640_sub_u128_at(out_lo, s0, s1, w);
    if (s2 != 0ULL) tg_i640_sub_u128_at(out_lo, s2, 0ULL, w + 2u);

    tg_i640_add_u128_at(out_hi, s0, s1, w);
    if (s2 != 0ULL) tg_i640_add_u128_at(out_hi, s2, 0ULL, w + 2u);
}

/* Signed comparison of two 640-bit two's-complement integers (-1, 0, +1). */
static inline int tg_i640_cmp(const tg_i640_t *a, const tg_i640_t *b) {
    int sa = (int)(a->limbs[9] >> 63);
    int sb = (int)(b->limbs[9] >> 63);
    if (sa != sb) return sa ? -1 : 1;
    for (int i = 9; i >= 0; --i) {
        if (a->limbs[i] != b->limbs[i]) {
            return (a->limbs[i] > b->limbs[i]) ? 1 : -1;
        }
    }
    return 0;
}

static inline unsigned tg_pos64(uint64_t v) {
    unsigned r = 0u;
    if (v >> 32) { r += 32u; v >>= 32; }
    if (v >> 16) { r += 16u; v >>= 16; }
    if (v >> 8)  { r += 8u;  v >>= 8;  }
    if (v >> 4)  { r += 4u;  v >>= 4;  }
    if (v >> 2)  { r += 2u;  v >>= 2;  }
    if (v >> 1)  { r += 1u;  v >>= 1;  }
    return r + (unsigned)(v & 1u);
}

static inline uint64_t tg_i640_bit_at(const uint64_t limbs[10], int pos) {
    if (pos < 0 || pos >= 640) return 0ULL;
    return (limbs[pos >> 6] >> ((unsigned)pos & 63u)) & 1ULL;
}

/* Convert exact tg_i640_t (value * 2^-282) to nearest-even IEEE-754 float64 bits
 * without floating-point arithmetic or libc/libm calls. */
static inline uint64_t tg_i640_to_f64_bits(const tg_i640_t *a) {
    uint64_t sign = (a->limbs[9] >> 63) & 1ULL;
    uint64_t mag[10];
    if (sign) {
        uint64_t carry = 1ULL;
        for (int i = 0; i < 10; ++i) {
            uint64_t inv = ~a->limbs[i];
            uint64_t s = inv + carry;
            carry = (s < inv) ? 1ULL : 0ULL;
            mag[i] = s;
        }
    } else {
        for (int i = 0; i < 10; ++i) mag[i] = a->limbs[i];
    }

    int msb = -1;
    for (int i = 9; i >= 0; --i) {
        if (mag[i] != 0ULL) {
            msb = (i << 6) + (int)tg_pos64(mag[i]) - 1;
            break;
        }
    }
    if (msb < 0) return 0ULL;

    /* Exact binary exponent is (msb - 282); double biased exp = msb + 741 */
    int exp_b = msb + 741;
    if (exp_b >= 2047) return (sign << 63) | (0x7FFULL << 52);

    /* Extract 53-bit significand with round-to-nearest-even */
    uint64_t sig = 0ULL;
    int low_bit = msb - 52;
    if (exp_b <= 0) {
        /* Subnormal range: shift right so bit at exponent -1074 aligns to bit 0 */
        int sub_low = -740 - 52; /* = -792; outside [0..639] => returns 0 */
        low_bit = sub_low;
    }

    for (int k = 0; k < 53; ++k) {
        int bpos = low_bit + k;
        if (bpos >= 0 && bpos < 640 && tg_i640_bit_at(mag, bpos)) {
            sig |= (1ULL << (unsigned)k);
        }
    }
    uint64_t rbit = tg_i640_bit_at(mag, low_bit - 1);
    uint64_t sticky = 0ULL;
    int s_top = low_bit - 2;
    if (s_top >= 0) {
        int top_limb = s_top >> 6;
        unsigned top_rem = (unsigned)s_top & 63u;
        for (int i = 0; i < top_limb && i < 10; ++i) {
            if (mag[i] != 0ULL) { sticky = 1ULL; break; }
        }
        if (!sticky && top_limb < 10) {
            uint64_t mask = (top_rem == 63u) ? ~0ULL : ((1ULL << (top_rem + 1u)) - 1ULL);
            if (mag[top_limb] & mask) sticky = 1ULL;
        }
    }
    if (rbit && (sticky || (sig & 1ULL))) {
        sig++;
        if (exp_b <= 0 && (sig & (1ULL << 52))) {
            exp_b = 1;
        } else if (exp_b > 0 && (sig & (1ULL << 53))) {
            sig >>= 1;
            exp_b++;
            if (exp_b >= 2047) return (sign << 63) | (0x7FFULL << 52);
        }
    }
    if (exp_b <= 0) {
        return (sign << 63) | (sig & 0x000FFFFFFFFFFFFFULL);
    }
    return (sign << 63) | ((uint64_t)exp_b << 52) | (sig & 0x000FFFFFFFFFFFFFULL);
}

static inline int tg_unpack_bf16(uint16_t w, int32_t *out_sw, unsigned *out_ew) {
    unsigned exp = (w >> 7) & 0xFFu;
    if (exp == 0xFFu) return 0; /* non-finite */
    unsigned mant = w & 0x7Fu;
    int32_t sig = (int32_t)(exp ? (128u | mant) : mant);
    *out_sw = (w >> 15) ? -sig : sig;
    *out_ew = exp ? exp : 1u;
    return 1;
}

static inline int tg_unpack_f32_bits(uint32_t u, int32_t *out_sx, unsigned *out_ex) {
    unsigned exp = (u >> 23) & 0xFFu;
    if (exp == 0xFFu) return 0; /* non-finite */
    uint32_t mant = u & 0x7FFFFFu;
    int32_t sig = (int32_t)(exp ? ((1u << 23) | mant) : mant);
    *out_sx = (u >> 31) ? -sig : sig;
    *out_ex = exp ? exp : 1u;
    return 1;
}

/* Compute exact full 640-bit integer dot product for a single row W_row[0..d-1] . x_bits[0..d-1]. */
static inline tg_status_t tier_gemv_exact_row_bits(
    const uint16_t *W_row,
    const uint32_t *x_bits,
    size_t d,
    tg_i640_t *out_acc
) {
    if (!W_row || !x_bits || !out_acc || d == 0u || d > SIZE_MAX / sizeof(*x_bits))
        return TG_ERR_ARG;
#if SIZE_MAX > UINT64_MAX
    if (d > UINT64_MAX) return TG_ERR_COUNT;
#endif
    tg_i640_zero(out_acc);
    for (size_t j = 0u; j < d; ++j) {
        int32_t sw = 0, sx = 0;
        unsigned ew = 0u, ex = 0u;
        if (!tg_unpack_bf16(W_row[j], &sw, &ew)) return TG_ERR_NONFINITE;
        if (!tg_unpack_f32_bits(x_bits[j], &sx, &ex)) return TG_ERR_NONFINITE;
        if (sw == 0 || sx == 0) continue;
        unsigned t = ew + ex; /* [2..508] */
        tg_i640_add_shifted(out_acc, (int64_t)sw * (int64_t)sx, t - 2u);
    }
    return TG_OK;
}

/* Start with tg_dot_t dot = {0}. Only append complete finite BF16 x F32
 * products, never a pruned argmax interval or a rounded tile. In units
 * of 2^-282 each product has magnitude < 2^538. With a uint64_t count
 * the exact sum has magnitude < 2^602, safely inside signed 640 bits. */
typedef struct {
    tg_i640_t sum;
    uint64_t count;
} tg_dot_t;

/* Addition modulo 2^640 is exact here by the bound above. Self-merge
 * doubles the sequence. A failed call leaves the destination unchanged. */
static inline tg_status_t tg_dot_merge(tg_dot_t *dst, const tg_dot_t *src) {
    if (!dst || !src) return TG_ERR_ARG;
    if (src->count > UINT64_MAX - dst->count) return TG_ERR_COUNT;
    uint64_t carry = 0;
    for (unsigned i = 0; i < 10; ++i) {
        uint64_t a = dst->sum.limbs[i], b = src->sum.limbs[i];
        uint64_t s = a + b, z = s + carry;
        carry = (s < a) | (z < s);
        dst->sum.limbs[i] = z;
    }
    dst->count += src->count;
    return TG_OK;
}

/* Append one chunk. No array is read for an empty chunk. */
static inline tg_status_t tg_dot_append_bits(
    tg_dot_t *dst, const uint16_t *weights, const uint32_t *inputs, size_t n
) {
    if (!dst) return TG_ERR_ARG;
    if (n == 0) return TG_OK;
    if (n > UINT64_MAX - dst->count) return TG_ERR_COUNT;
    tg_dot_t chunk;
    tg_status_t rc = tier_gemv_exact_row_bits(weights, inputs, n, &chunk.sum);
    if (rc != TG_OK) return rc;
    chunk.count = (uint64_t)n;
    return tg_dot_merge(dst, &chunk);
}

/* Caller-owned workspaces required for tier_gemv_argmax_bits():
 *   sx[d], ex[d], acc[V], rem_cnt[V], rem_tmax[V], pruned[V].
 */
static inline tg_status_t tier_gemv_argmax_bits(
    const uint16_t *W,
    size_t V,
    size_t d,
    const uint32_t *x_bits,
    size_t min_tiers,
    int32_t *sx,
    uint16_t *ex,
    tg_i640_t *acc,
    size_t *rem_cnt,
    uint16_t *rem_tmax,
    uint8_t *pruned,
    tg_stats_t *stats_out
) {
    if (!W || !x_bits || !sx || !ex || !acc || !rem_cnt || !rem_tmax || !pruned ||
        !V || !d || V > SIZE_MAX / sizeof(*acc) || V > SIZE_MAX / sizeof(*W) / d ||
        d > SIZE_MAX / sizeof(*x_bits)) {
        return TG_ERR_ARG;
    }
#if SIZE_MAX > UINT64_MAX
    if (V > UINT64_MAX / d) return TG_ERR_COUNT;
#endif

    for (size_t j = 0u; j < d; ++j) {
        int32_t sxi = 0;
        unsigned exi = 0u;
        if (!tg_unpack_f32_bits(x_bits[j], &sxi, &exi)) return TG_ERR_NONFINITE;
        sx[j] = sxi;
        ex[j] = (uint16_t)exi;
    }

    uint64_t global_tiers[8] = { 0ULL };
    uint64_t muls_full = 0ULL;

    /* Pass 0: exponents and zeros (zero multiplications sw * sx). Validates W finite,
     * builds active tier bitmask [2..508], and counts remaining cells per row. */
    for (size_t r = 0u; r < V; ++r) {
        tg_i640_zero(&acc[r]);
        pruned[r] = 0u;
        size_t cnt = 0u;
        unsigned tmax = 0u;
        const uint16_t *row = W + r * d;
        for (size_t j = 0u; j < d; ++j) {
            uint16_t w = row[j];
            unsigned ew = (w >> 7) & 0xFFu;
            if (ew == 0xFFu) return TG_ERR_NONFINITE;
            if ((w & 0x7FFFu) == 0u || sx[j] == 0) continue;
            unsigned t = (ew ? ew : 1u) + (unsigned)ex[j];
            global_tiers[t >> 6] |= (1ULL << (t & 63u));
            cnt++;
            if (t > tmax) tmax = t;
        }
        rem_cnt[r] = cnt;
        rem_tmax[r] = (uint16_t)tmax;
        muls_full += (uint64_t)cnt;
    }

    size_t total_active = 0u;
    for (int w = 0; w < 8; ++w) {
        uint64_t m = global_tiers[w];
        while (m) {
            total_active++;
            m &= (m - 1ULL);
        }
    }

    tg_stats_t st;
    st.best_row = 0u;
    st.tie_count = (total_active == 0u) ? V : 1u;
    st.tiers_evaluated = 0u;
    st.total_active_tiers = total_active;
    st.muls_performed = 0ULL;
    st.muls_full = muls_full;
    st.certified_early = 0;
    st.exact_tie = (total_active == 0u && V > 1u) ? 1 : 0;

    if (total_active == 0u) {
        if (stats_out) *stats_out = st;
        return TG_OK;
    }

    /* Descend active tiers from coarsest (508) to finest (2). */
    for (int t = 508; t >= 2; --t) {
        if (!((global_tiers[(unsigned)t >> 6] >> ((unsigned)t & 63u)) & 1ULL)) continue;
        st.tiers_evaluated++;

        for (size_t r = 0u; r < V; ++r) {
            if (pruned[r] || rem_cnt[r] == 0u || (int)rem_tmax[r] < t) continue;
            const uint16_t *row = W + r * d;
            int64_t tier_sum = 0;
            size_t new_cnt = 0u;
            unsigned new_tmax = 0u;
            for (size_t j = 0u; j < d; ++j) {
                /* Carry into the wide sum even when the next column is
                 * zero or belongs to another tier. Each subtotal has
                 * magnitude < 4096 * 2^32, independently of row length. */
                if (j && (j & 4095u) == 0u) {
                    tg_i640_add_shifted(&acc[r], tier_sum, (unsigned)t - 2u);
                    tier_sum = 0;
                }
                uint16_t w = row[j];
                if ((w & 0x7FFFu) == 0u || sx[j] == 0) continue;
                unsigned ew_raw = (w >> 7) & 0xFFu;
                unsigned ew = ew_raw ? ew_raw : 1u;
                unsigned u = ew + (unsigned)ex[j];
                if ((int)u == t) {
                    int32_t sig = (int32_t)(ew_raw ? (128u | (w & 0x7Fu)) : (w & 0x7Fu));
                    int32_t sw = (w >> 15) ? -sig : sig;
                    tier_sum += (int64_t)sw * (int64_t)sx[j];
                    st.muls_performed++;
                } else if ((int)u < t) {
                    new_cnt++;
                    if (u > new_tmax) new_tmax = u;
                }
            }
            if (tier_sum != 0) {
                tg_i640_add_shifted(&acc[r], tier_sum, (unsigned)t - 2u);
            }
            rem_cnt[r] = new_cnt;
            rem_tmax[r] = (uint16_t)new_tmax;
        }

        if (V >= 2u && st.tiers_evaluated >= min_tiers && st.tiers_evaluated < total_active) {
            size_t best = 0u;
            int has_best = 0;
            for (size_t r = 0u; r < V; ++r) {
                if (pruned[r]) continue;
                if (!has_best || tg_i640_cmp(&acc[r], &acc[best]) > 0) {
                    best = r;
                    has_best = 1;
                }
            }
            tg_i640_t best_lo, best_hi;
            tg_i640_bound_pair(&acc[best], (uint64_t)rem_cnt[best], (unsigned)rem_tmax[best], &best_lo, &best_hi);
            size_t remaining_rivals = 0u;
            for (size_t r = 0u; r < V; ++r) {
                if (r == best || pruned[r]) continue;
                tg_i640_t r_lo, r_hi;
                tg_i640_bound_pair(&acc[r], (uint64_t)rem_cnt[r], (unsigned)rem_tmax[r], &r_lo, &r_hi);
                if (tg_i640_cmp(&best_lo, &r_hi) > 0) {
                    pruned[r] = 1u;
                } else {
                    remaining_rivals++;
                }
            }
            st.best_row = best;
            if (remaining_rivals == 0u) {
                st.certified_early = 1;
                st.tie_count = 1u;
                st.exact_tie = 0;
                if (stats_out) *stats_out = st;
                return TG_OK;
            }
        }
    }

    /* Full tier exhaustion: choose lowest-index maximum among unpruned rows and count exact ties. */
    size_t best = 0u;
    int has_best = 0;
    for (size_t r = 0u; r < V; ++r) {
        if (pruned[r]) continue;
        if (!has_best || tg_i640_cmp(&acc[r], &acc[best]) > 0) {
            best = r;
            has_best = 1;
        }
    }
    size_t ties = 0u;
    for (size_t r = 0u; r < V; ++r) {
        if (!pruned[r] && tg_i640_cmp(&acc[r], &acc[best]) == 0) ties++;
    }
    st.best_row = best;
    st.tie_count = ties;
    st.exact_tie = (ties > 1u) ? 1 : 0;
    if (stats_out) *stats_out = st;
    return TG_OK;
}

/* Compare the unrounded scores on a supplied subset, or every row when
 * rows == NULL and count == height. Lowest index wins a genuine tie.
 * This function measures scores even for a singleton. A caller with a
 * certified unique survivor already knows its index and can skip the call. */
static inline tg_status_t tier_gemv_best_row_bits(
    const uint16_t *w, size_t height, size_t width, const uint32_t *x,
    const uint32_t *rows, size_t count, size_t *winner
) {
    if (!w || !x || !winner || !width || !count || count > height ||
        (!rows && count != height) || height > SIZE_MAX / width / sizeof(*w))
        return TG_ERR_ARG;
    tg_i640_t best;
    size_t index = 0;
    for (size_t i = 0; i < count; ++i) {
        size_t row = rows ? rows[i] : i;
        if (row >= height) return TG_ERR_ARG;
        tg_i640_t score;
        tg_status_t rc = tier_gemv_exact_row_bits(w + row * width, x, width, &score);
        if (rc != TG_OK) return rc;
        int order = i ? tg_i640_cmp(&score, &best) : 1;
        if (order > 0 || (order == 0 && row < index)) {
            best = score;
            index = row;
        }
    }
    *winner = index;
    return TG_OK;
}

#ifdef __cplusplus
}
#endif

#endif /* TIER_GEMV_H */
