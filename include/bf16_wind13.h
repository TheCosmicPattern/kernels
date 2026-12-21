/*
 * bf16_wind13.h — lossless BF16 rows and carry-save buckets (C99)
 *
 * Overview:
 *   IEEE-754 bfloat16 stores [sign:1 | exp:8 | mant:7] = 16 bits/weight.
 *   In the trained rows measured, the exponents span at most 32 consecutive values
 *   (max_exp - min_exp <= 31): in SmolLM2-135M-Instruct, all 204,672 rows of its
 *   134,479,872 2D weights do, the widest spanning 28. That is a measurement, not a
 *   law. With either signed zero present, the minimum field is 0: a maximum
 *   exponent field of 31 fits, and 32 is the first one refused.
 *
 *   bf16_wind13 stores one 1-byte base exponent `min_exp` per row and packs each
 *   weight losslessly into 13 bits:
 *       desc13 = (sign << 12) | ((exp - min_exp) << 7) | mantissa
 *   using 1 + ceil(13*K/8) bytes for K weights (937 bytes for K=576),
 *   bit-exact reconstruction, O(1) random-access row offsets without decompressing
 *   preceding rows. Packing uses integer shifts and bit operations.
 *
 * Explicit Scope & Safety Guard:
 *   If max_exp - min_exp > 31 (e.g., unnormalized synthetic
 *   data mixing 0.0 with 1e38 in the same row), bf16_wind13_measure_row() reports
 *   span > 31 and bf16_wind13_pack_row() returns BF16_WIND13_ERR_SPAN_OVERFLOW
 *   without truncating or corrupting weights.
 *
 * License: Apache-2.0
 * Dependencies: <stddef.h>, <stdint.h> only (freestanding C99, zero libc calls).
 */
#ifndef BF16_WIND13_H
#define BF16_WIND13_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    BF16_WIND13_OK                = 0,
    BF16_WIND13_ERR_SPAN_OVERFLOW = 1, /* row exponent span > 31 (inapplicable to 5-bit offset) */
    BF16_WIND13_ERR_BUF_TOO_SMALL = 2, /* caller output buffer smaller than packed byte size    */
    BF16_WIND13_ERR_INVALID_ARG   = 3
} bf16_wind13_status_t;

typedef struct {
    uint8_t min_exp;
    uint8_t max_exp;
    uint8_t span;       /* max_exp - min_exp for a measured row */
    uint8_t applicable; /* 1 for an empty row or a supplied row with span <= 31 */
} bf16_wind13_row_meta_t;

/* 1 + ceil(13*K/8), or zero if that size does not fit size_t.
 * Divide K into complete eight-weight groups before forming bit counts. */
static inline size_t bf16_wind13_row_bytes(size_t K) {
    size_t groups = K >> 3, last = K & 7u;
    size_t tail = 1u + (((last << 3) + (last << 2) + last + 7u) >> 3);
    if (groups > (SIZE_MAX-tail)/13u) return 0;
    return (groups << 3) + (groups << 2) + groups + tail;
}

/* Measure exponent range of a BF16 row without modifying data. */
static inline bf16_wind13_row_meta_t bf16_wind13_measure_row(const uint16_t *w, size_t K) {
    bf16_wind13_row_meta_t meta;
    if (!w || K == 0u) {
        meta.min_exp = 0u;
        meta.max_exp = 0u;
        meta.span = 0u;
        meta.applicable = (K == 0u); /* A missing nonempty row has no measured span. */
        return meta;
    }
    uint8_t lo = 255u;
    uint8_t hi = 0u;
    for (size_t j = 0u; j < K; ++j) {
        uint8_t e = (uint8_t)((w[j] >> 7) & 0xFFu);
        if (e < lo) lo = e;
        if (e > hi) hi = e;
    }
    meta.min_exp = lo;
    meta.max_exp = hi;
    meta.span = (uint8_t)(hi - lo);
    meta.applicable = (meta.span <= 31u) ? 1u : 0u;
    return meta;
}

/* Losslessly pack K BF16 weights into out_bytes (must hold >= bf16_wind13_row_bytes(K)).
 * Layout:
 *   out_bytes[0]      = min_exp
 *   out_bytes[1..]    = little-endian bitstream of K 13-bit descriptors:
 *                       bits [6:0]   = mantissa (7 bits)
 *                       bits [11:7]  = exp - min_exp (5 bits, in 0..31)
 *                       bit  [12]    = sign (1 bit)
 */
static inline bf16_wind13_status_t bf16_wind13_pack_row(
    const uint16_t *w,
    size_t K,
    uint8_t *out_bytes,
    size_t out_cap,
    size_t *out_written
) {
    if (!w || !out_bytes) return BF16_WIND13_ERR_INVALID_ARG;
    size_t need = bf16_wind13_row_bytes(K);
    if (!need || K > SIZE_MAX / sizeof(*w)) return BF16_WIND13_ERR_INVALID_ARG;
    if (out_cap < need) return BF16_WIND13_ERR_BUF_TOO_SMALL;

    bf16_wind13_row_meta_t meta = bf16_wind13_measure_row(w, K);
    if (!meta.applicable) return BF16_WIND13_ERR_SPAN_OVERFLOW;

    out_bytes[0] = meta.min_exp;
    size_t pos = 1u;
    uint64_t acc = 0u;
    unsigned nbits = 0u;

    for (size_t j = 0u; j < K; ++j) {
        uint16_t x = w[j];
        uint64_t s = (uint64_t)((x >> 15) & 1u);
        uint64_t e = (uint64_t)(((x >> 7) & 0xFFu) - meta.min_exp);
        uint64_t m = (uint64_t)(x & 0x7Fu);
        uint64_t desc13 = (s << 12) | (e << 7) | m;

        acc |= (desc13 << nbits);
        nbits += 13u;
        while (nbits >= 8u) {
            out_bytes[pos++] = (uint8_t)(acc & 0xFFu);
            acc >>= 8;
            nbits -= 8u;
        }
    }
    if (nbits > 0u) {
        out_bytes[pos++] = (uint8_t)(acc & 0xFFu);
    }
    if (out_written) *out_written = pos;
    return BF16_WIND13_OK;
}

/* Bit-exact lossless unpack of K BF16 weights from a single packed row. */
static inline bf16_wind13_status_t bf16_wind13_unpack_row(
    const uint8_t *in_bytes,
    size_t in_len,
    size_t K,
    uint16_t *out_w
) {
    if (!in_bytes || !out_w) return BF16_WIND13_ERR_INVALID_ARG;
    size_t need = bf16_wind13_row_bytes(K);
    if (!need || K > SIZE_MAX / sizeof(*out_w)) return BF16_WIND13_ERR_INVALID_ARG;
    if (in_len < need) return BF16_WIND13_ERR_BUF_TOO_SMALL;

    uint16_t min_exp = (uint16_t)in_bytes[0];
    size_t pos = 1u;
    uint64_t acc = 0u;
    unsigned nbits = 0u;

    for (size_t j = 0u; j < K; ++j) {
        while (nbits < 13u && pos < need) {
            acc |= ((uint64_t)in_bytes[pos++]) << nbits;
            nbits += 8u;
        }
        uint16_t desc13 = (uint16_t)(acc & 0x1FFFu);
        acc >>= 13;
        nbits -= 13u;

        uint16_t s = (uint16_t)((desc13 >> 12) & 1u);
        uint16_t e = (uint16_t)(((desc13 >> 7) & 0x1Fu) + min_exp);
        uint16_t m = (uint16_t)(desc13 & 0x7Fu);
        out_w[j] = (uint16_t)((s << 15) | (e << 7) | m);
    }
    return BF16_WIND13_OK;
}

/*
 * Accumulate directly from packed descriptors. There are 64 buckets:
 * 32 exponent offsets for each of two signs. Each bucket holds two uint64_t
 * words (sum and carry), so the bucket array occupies 1,024 bytes.
 *
 * Compared to a naive 256-exponent bucket plane (8,192 B), this shrinks the
 * active carry-save plane 8x down to 1,024 B (16 cache lines of 64 B, or 8 of 128 B as on
 * Apple Silicon), with one bucket per relative exponent where the larger plane has one per
 * exponent. col_lut128 has the layout of exact_dot_f40.h's col_lut (exact_col_build()).
 * examples/bf16_wind13_example.c checks every bucket against a sum formed independently.
 * That check found (2026-12-02) that exponent field 0 was read with an implicit leading
 * one, so an exact zero added 128 * q and a subnormal (128 + m) * q; both are now read
 * as exact_dot_f40.h reads them.
 *
 * Bucket sums use unsigned 64-bit arithmetic; an ordinary integer total is
 * exact when it fits in 64 bits. The packed row and lookup table are separate
 * from the bucket array. Bucket offset j represents exponent field in_bytes[0] + j.
 * To combine rows at a common activation scale, align occupied buckets by
 * that field and sign. Equal offsets alone can denote different powers of two.
 * Packing preserves nonfinite bit patterns as well;
 * the bucket arithmetic models finite weights.
 *
 * Inputs:
 *   in_bytes   : packed row from bf16_wind13_pack_row()
 *   K          : number of columns in the row
 *   col_lut128 : caller-built per-column 128-entry mantissa lookup table (K * 128 u64s)
 *   act_sgn    : per-column activation sign bit (0 = positive, 1 = negative)
 *   bk32_csa   : 128 x uint64_t (1,024 B) zero-initialized carry-save bucket plane
 */
static inline bf16_wind13_status_t bf16_wind13_accum_csa64(
    const uint8_t *in_bytes,
    size_t in_len,
    size_t K,
    const uint64_t *col_lut128,
    const uint8_t *act_sgn,
    uint64_t bk32_csa[128]
) {
    if (!in_bytes || !col_lut128 || !act_sgn || !bk32_csa) {
        return BF16_WIND13_ERR_INVALID_ARG;
    }
    size_t need = bf16_wind13_row_bytes(K);
    if (!need || K > SIZE_MAX / (128u * sizeof(*col_lut128))) return BF16_WIND13_ERR_INVALID_ARG;
    if (in_len < need) return BF16_WIND13_ERR_BUF_TOO_SMALL;

    const uint32_t min_exp = (uint32_t)in_bytes[0];
    size_t pos = 1u;
    uint64_t acc = 0u;
    unsigned nbits = 0u;

    for (size_t j = 0u; j < K; ++j) {
        while (nbits < 13u && pos < need) {
            acc |= ((uint64_t)in_bytes[pos++]) << nbits;
            nbits += 8u;
        }
        uint32_t desc13 = (uint32_t)(acc & 0x1FFFu);
        acc >>= 13;
        nbits -= 13u;

        uint32_t rel_e = (desc13 >> 7) & 0x1Fu;
        uint32_t mant7 = desc13 & 0x7Fu;
        uint64_t term = col_lut128[(j << 7) | (size_t)mant7];
        if (min_exp == 0u && rel_e == 0u) {
            /* Exponent field 0 has no implicit leading one: +-0 adds nothing, and a
             * subnormal is mant7 * 2^-133 = (2 * mant7) * 2^-134, read as
             * exact_dot_f40.h reads it. */
            if (mant7 == 0u) continue;
            term = (term - col_lut128[j << 7]) << 1;
        }
        uint32_t face = ((desc13 >> 12) ^ (uint32_t)(act_sgn[j] & 1u)) << 5;
        uint32_t bidx = (face | rel_e) << 1;

        /* 3:2 carry-save addition (S, C) <- CSA(S, C, term) */
        uint64_t s = bk32_csa[bidx];
        uint64_t c = bk32_csa[bidx | 1u];
        uint64_t x = s ^ c;
        bk32_csa[bidx]      = x ^ term;
        bk32_csa[bidx | 1u] = ((s & c) | (term & x)) << 1;
    }
    return BF16_WIND13_OK;
}

#ifdef __cplusplus
}
#endif

#endif /* BF16_WIND13_H */
