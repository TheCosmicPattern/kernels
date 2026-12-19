/*
 * bf16_secded_inplace.h — Zero-Byte-Overhead Transverse Self-Authenticated SECDED
 *                         for bfloat16 Weight Memory (Freestanding C99)
 *
 * Overview:
 *   Protects the catastrophic upper 14 bits (sign, 8-bit exponent, top 5 mantissa bits)
 *   of every 16-weight bfloat16 block using ZERO extra bytes of storage, by storing a
 *   32-bit self-authenticated transverse SECDED + GF(16)-cubic parity codeword across
 *   the 2 lowest mantissa bits (b0..b1) of its adjacent partner 16-weight block.
 *
 * Honest Engineering Trade-Off (Scope Guard):
 *   - Storage overhead: 0 extra bytes (exact 16.0 bpw in-place layout).
 *   - Precision trade-off: repurposes the 2 least-significant mantissa bits (b0..b1) of
 *     each weight (a change of up to 3 parts in 128, 2.34%, leaving 5 mantissa bits — still
 *     8x finer than FP8 E5M2's 2 mantissa bits) in exchange for protecting all 14 upper
 *     bits (where single-bit exponent/sign silent data corruption causes NaN / 1e38 blowups).
 *   - Bit-exact recovery applies to bits [15:2] of every protected block; use bf16_wind13.h
 *     instead when strict 16-bit lossless weight preservation is required.
 *
 * Parity Layout Inside Partner Block's 32 LSB Bits (16 weights x 2 bits = 32 bits):
 *   bits  0..13 (14b) : P14       = XOR_{k=0..15} (W_blk[k] >> 2)
 *   bits 14..17 ( 4b) : POS4      = XOR_{k=0..15} (parity(W_blk[k] >> 2) ? k : 0)
 *   bit  18     ( 1b) : P_ALL     = XOR_{k=0..15}  parity(W_blk[k] >> 2)
 *   bits 19..22 ( 4b) : POS4_CUBE = XOR_{k=0..15} (parity(W_blk[k] >> 2) ? GF16_CUBE[k] : 0)
 *                       Satisfies (a^b^c)^3 ^ a^3 ^ b^3 ^ c^3 = (a^b)(b^c)(c^a) != 0 in GF(16)
 *                       across all C(16,3) = 560 distinct 3-weight triples!
 *   bits 23..30 ( 8b) : CRC8      = CRC-8 (poly 0x07, IV 0xA5) over RECT and bits 0..22
 *                       Nonzero IV catches all-zero memory wipes and partner parity tampering!
 *   bit  31     ( 1b) : RECT      = parity of XOR_{k odd} ((W_blk[k] >> 2) & 0x2AAA): a 2x2
 *                       rectangle of flips (two weights, two bit positions) that changes
 *                       no row or column parity changes this bit whenever the two weights
 *                       differ in index parity and the two bits in position parity.
 *                       The CRC covers it (24 bits: RECT, then bits 22..0). Until 2026-12-02
 *                       this bit was reserved and the CRC covered 23 bits; data encoded
 *                       then reads as a corrupt code and must be encoded again.
 *
 * Four Exhaustive Outcomes:
 *   BF16_ECC_CLEAN           (0): CRC8 valid, all syndromes 0 -> block untouched.
 *   BF16_ECC_REPAIRED        (1): CRC8 valid, 1-bit flip in bits [15:2] -> repaired bit-exact.
 *   BF16_ECC_MULTI_DETECTED  (2): CRC8 valid, a fault that is not one flip -> flagged. Every 2-bit
 *                                 fault is flagged; some 3-bit faults are not: two flips in one
 *                                 weight and one in another at a shared bit read as one flip and
 *                                 are "repaired" wrongly (31,136 of the 1,848,224 triples in a block,
 *                                 down from 43,680 before the rectangle bit; examples/
 *                                 bf16_secded_inplace_example.c).
 *   BF16_ECC_PARITY_CORRUPT  (3): Partner CRC8 mismatch -> data block left 100% untouched.
 *
 * Dependencies: <stddef.h>, <stdint.h> only (zero libc, zero float, zero mul/div).
 * Optional balanced rectangle format (BF16_ECC_RECT_BALANCED): bit 31 uses the
 * 16 x 14 binary character matrix M[k,b]=parity(k & b). It catches 5,824
 * of 10,920 rectangles, optimal for one binary linear check (legacy: 3,136).
 * Its CRC uses a distinct IV 0x5A; legacy APIs remain bit-for-bit unchanged.
 * Select the format explicitly for encoding and every healing operation.
 * Migrate from a verified clean copy, never by re-encoding suspect data.
 * License: Apache-2.0
 */
#ifndef BF16_SECDED_INPLACE_H
#define BF16_SECDED_INPLACE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    BF16_ECC_CLEAN          = 0,
    BF16_ECC_REPAIRED       = 1,
    BF16_ECC_MULTI_DETECTED = 2,
    BF16_ECC_PARITY_CORRUPT = 3
} bf16_ecc_status_t;

typedef enum {
    BF16_ECC_RECT_LEGACY = 0,
    BF16_ECC_RECT_BALANCED = 1
} bf16_ecc_rect_format_t;

typedef struct {
    size_t clean;
    size_t repaired;
    size_t multi_detected;
    size_t parity_corrupt;
} bf16_ecc_stats_t;

/* Exact cube map x -> x^3 in GF(2^4) / (x^4 + x + 1) for x in 0..15.
 * Guarantees 560/560 triple non-collision: (a^b^c)^3 ^ a^3 ^ b^3 ^ c^3 != 0. */
static const uint8_t BF16_ECC_GF16_CUBE[16] = {
    0x0u, 0x1u, 0x8u, 0xFu, 0xCu, 0xAu, 0x1u, 0x1u,
    0xAu, 0xFu, 0xFu, 0xCu, 0x8u, 0xAu, 0x8u, 0xCu
};

/* Even parity of a 14-bit value (returns 0 or 1; zero multiply). */
static inline uint32_t bf16_ecc_parity14(uint32_t v) {
    v ^= v >> 8;
    v ^= v >> 4;
    v ^= v >> 2;
    v ^= v >> 1;
    return v & 1u;
}

/* Population count of a 14-bit value (pure shift/add; zero multiply). */
static inline uint32_t bf16_ecc_popcnt14(uint32_t v) {
    v = (v & 0x5555u) + ((v >> 1) & 0x5555u);
    v = (v & 0x3333u) + ((v >> 2) & 0x3333u);
    v = (v & 0x0F0Fu) + ((v >> 4) & 0x0F0Fu);
    return (v + (v >> 8)) & 0x1Fu;
}

/* Branchless CRC-8 (polynomial 0x07, IV 0xA5) over 23-bit payload.
 * Nonzero IV 0xA5 ensures an all-zero wipe does not pass: over zeros this gives 0x44, and the
 * 24-bit form below 0x88, never 0x00. */
static inline uint32_t bf16_ecc_crc8_23b(uint32_t payload23) {
    uint32_t crc = 0xA5u;
    for (int i = 22; i >= 0; --i) {
        uint32_t fb = ((crc >> 7) ^ ((payload23 >> (unsigned)i) & 1u)) & 1u;
        uint32_t mask = (uint32_t)0u - fb;
        crc = ((crc << 1) & 0xFFu) ^ (0x07u & mask);
    }
    return crc & 0xFFu;
}

/* CRC-8 as above over 24 bits: the rectangle bit first, then payload bits 22..0. */
static inline uint32_t bf16_ecc_crc8_24b_format(uint32_t rect1, uint32_t payload23,
                                             bf16_ecc_rect_format_t format) {
    uint32_t crc = format == BF16_ECC_RECT_BALANCED ? 0x5Au : 0xA5u;
    uint32_t fb0 = ((crc >> 7) ^ (rect1 & 1u)) & 1u;
    crc = ((crc << 1) & 0xFFu) ^ (0x07u & ((uint32_t)0u - fb0));
    for (int i = 22; i >= 0; --i) {
        uint32_t fb = ((crc >> 7) ^ ((payload23 >> (unsigned)i) & 1u)) & 1u;
        uint32_t mask = (uint32_t)0u - fb;
        crc = ((crc << 1) & 0xFFu) ^ (0x07u & mask);
    }
    return crc & 0xFFu;
}

static inline uint32_t bf16_ecc_crc8_24b(uint32_t rect1, uint32_t payload23) {
    return bf16_ecc_crc8_24b_format(rect1, payload23, BF16_ECC_RECT_LEGACY);
}

/* Every two distinct columns of this mask disagree in exactly eight rows.
 * Therefore each column pair attains the maximum 8*8 odd rectangles. */
static const uint16_t BF16_ECC_BALANCED_MASK[16] = {
    0x0000u, 0x2AAAu, 0x0CCCu, 0x2666u, 0x30F0u, 0x1A5Au, 0x3C3Cu, 0x1696u, 0x3F00u, 0x15AAu, 0x33CCu, 0x1966u, 0x0FF0u, 0x255Au, 0x033Cu, 0x2996u
};
static inline uint32_t bf16_ecc_rect_mask(uint32_t k, bf16_ecc_rect_format_t format) {
    if (format == BF16_ECC_RECT_BALANCED) return BF16_ECC_BALANCED_MASK[k];
    return 0x2AAAu & ((uint32_t)0u - (k & 1u));
}

/* Compute the 32-bit transverse SECDED code over blk[0..15] upper 14 bits. */
static inline uint32_t bf16_ecc_compute_code_format(const uint16_t blk[16], bf16_ecc_rect_format_t format) {
    uint32_t p14 = 0u, pos4 = 0u, pall = 0u, pcube = 0u, rect = 0u;
    for (uint32_t k = 0u; k < 16u; ++k) {
        uint32_t hi = ((uint32_t)blk[k]) >> 2;
        rect ^= hi & bf16_ecc_rect_mask(k, format);
        uint32_t par = bf16_ecc_parity14(hi);
        uint32_t pm = (uint32_t)0u - par;
        p14   ^= hi;
        pos4  ^= (k & pm);
        pall  ^= par;
        pcube ^= (((uint32_t)BF16_ECC_GF16_CUBE[k]) & pm);
    }
    uint32_t payload23 = (p14 & 0x3FFFu)
                       | ((pos4 & 0xFu) << 14)
                       | ((pall & 1u) << 18)
                       | ((pcube & 0xFu) << 19);
    uint32_t r = bf16_ecc_parity14(rect);
    uint32_t crc8 = bf16_ecc_crc8_24b_format(r, payload23, format);
    return payload23 | (crc8 << 23) | (r << 31);
}

static inline uint32_t bf16_ecc_compute_code(const uint16_t blk[16]) {
    return bf16_ecc_compute_code_format(blk, BF16_ECC_RECT_LEGACY);
}

/* Pack / unpack the 32-bit code across b0..b1 of 16 partner BF16 weights. */
static inline void bf16_ecc_pack_lsb2(uint16_t partner[16], uint32_t code31) {
    for (uint32_t k = 0u; k < 16u; ++k) {
        uint32_t bits2 = (code31 >> (k << 1)) & 3u;
        partner[k] = (uint16_t)((((uint32_t)partner[k]) & ~3u) | bits2);
    }
}

static inline uint32_t bf16_ecc_unpack_lsb2(const uint16_t partner[16]) {
    uint32_t code = 0u;
    for (uint32_t k = 0u; k < 16u; ++k) {
        code |= (((uint32_t)partner[k]) & 3u) << (k << 1);
    }
    return code;
}

/* Encode an entire row of BF16 weights in-place (processes pairs of 16-weight blocks,
 * i.e. floor(n_weights / 32) * 32 weights, with ZERO extra bytes). */
static inline void bf16_ecc_encode_row_format(uint16_t *row, size_t n_weights, bf16_ecc_rect_format_t format) {
    for (size_t b = 0u; b + 32u <= n_weights; b += 32u) {
        uint32_t c0 = bf16_ecc_compute_code_format(&row[b], format);
        uint32_t c1 = bf16_ecc_compute_code_format(&row[b + 16u], format);
        bf16_ecc_pack_lsb2(&row[b + 16u], c0);
        bf16_ecc_pack_lsb2(&row[b], c1);
    }
}

static inline void bf16_ecc_encode_row(uint16_t *row, size_t n_weights) {
    bf16_ecc_encode_row_format(row, n_weights, BF16_ECC_RECT_LEGACY);
}

/* Verify and heal 16-weight block `blk` using its partner block `partner`.
 * If BF16_ECC_REPAIRED is returned and out_pos/out_mask are non-NULL, reports exact weight
 * index (0..15) and flipped bitmask (within bits [15:2]). */
static inline bf16_ecc_status_t bf16_ecc_heal_block_format(
    uint16_t blk[16],
    const uint16_t partner[16],
    uint32_t *out_pos,
    uint16_t *out_mask,
    bf16_ecc_rect_format_t format
) {
    uint32_t stored = bf16_ecc_unpack_lsb2(partner);
    uint32_t st_pay = stored & 0x7FFFFFu;
    uint32_t st_r = stored >> 31;
    uint32_t st_crc = (stored >> 23) & 0xFFu;
    if (st_crc != bf16_ecc_crc8_24b_format(st_r, st_pay, format)) {
        return BF16_ECC_PARITY_CORRUPT;
    }

    uint32_t live_all = bf16_ecc_compute_code_format(blk, format);
    uint32_t live = live_all & 0x7FFFFFu;
    uint32_t diff = live ^ st_pay;
    uint32_t drect = (live_all >> 31) ^ st_r;
    if (diff == 0u && drect == 0u) {
        return BF16_ECC_CLEAN;
    }

    uint32_t dp14   = diff & 0x3FFFu;
    uint32_t dpos4  = (diff >> 14) & 0xFu;
    uint32_t dpall  = (diff >> 18) & 1u;
    uint32_t dpcube = (diff >> 19) & 0xFu;

    if (dpall == 1u
        && bf16_ecc_popcnt14(dp14) == 1u
        && dpcube == (uint32_t)BF16_ECC_GF16_CUBE[dpos4]
        /* one flip changes RECT iff the selected mask contains it */
        && drect == ((dp14 & bf16_ecc_rect_mask(dpos4, format)) != 0u ? 1u : 0u)) {
        uint16_t mask = (uint16_t)(dp14 << 2);
        blk[dpos4] ^= mask;
        if (out_pos)  *out_pos  = dpos4;
        if (out_mask) *out_mask = mask;
        return BF16_ECC_REPAIRED;
    }

    return BF16_ECC_MULTI_DETECTED;
}

static inline bf16_ecc_status_t bf16_ecc_heal_block(
    uint16_t blk[16], const uint16_t partner[16], uint32_t *out_pos, uint16_t *out_mask
) {
    return bf16_ecc_heal_block_format(blk, partner, out_pos, out_mask, BF16_ECC_RECT_LEGACY);
}

/* Heal a block as above and, where that flags a fault it cannot repair, repair a whole-word
 * overwrite of one weight: if exactly one weight's exponent field lies outside [emin, emax]
 * (the range the caller knows its weights lie in; exponent field 0 is never counted), the column
 * parity P14 is that weight's change in its upper 14 bits. It is undone, and the result is kept
 * only if the whole block then matches the whole stored code, syndromes, CRC and rectangle bit;
 * otherwise the change is reverted and the block stays flagged. A second weight changed by an
 * even number of bits at the same time can still pass that test (examples/
 * bf16_secded_inplace_example.c counts it). */
static inline bf16_ecc_status_t bf16_ecc_heal_block_ranged_format(
    uint16_t blk[16],
    const uint16_t partner[16],
    uint32_t emin,
    uint32_t emax,
    uint32_t *out_pos,
    uint16_t *out_mask,
    bf16_ecc_rect_format_t format
) {
    bf16_ecc_status_t s = bf16_ecc_heal_block_format(blk, partner, out_pos, out_mask, format);
    if (s != BF16_ECC_MULTI_DETECTED) return s;
    uint32_t stored = bf16_ecc_unpack_lsb2(partner);
    uint32_t dp14 = (bf16_ecc_compute_code_format(blk, format) ^ stored) & 0x3FFFu;
    if (dp14 == 0u) return s;
    uint32_t k_out = 16u, n_out = 0u;
    for (uint32_t k = 0u; k < 16u; ++k) {
        uint32_t e = ((uint32_t)blk[k] >> 7) & 0xFFu;
        if (e != 0u && (e < emin || e > emax)) { k_out = k; n_out++; }
    }
    if (n_out != 1u) return s;
    uint16_t mask = (uint16_t)(dp14 << 2);
    blk[k_out] ^= mask;
    if (bf16_ecc_compute_code_format(blk, format) != stored) { blk[k_out] ^= mask; return s; }
    if (out_pos)  *out_pos  = k_out;
    if (out_mask) *out_mask = mask;
    return BF16_ECC_REPAIRED;
}

static inline bf16_ecc_status_t bf16_ecc_heal_block_ranged(
    uint16_t blk[16], const uint16_t partner[16], uint32_t emin, uint32_t emax,
    uint32_t *out_pos, uint16_t *out_mask
) {
    return bf16_ecc_heal_block_ranged_format(blk, partner, emin, emax, out_pos, out_mask,
                                            BF16_ECC_RECT_LEGACY);
}

/* Verify and heal an entire BF16 row of length n_weights (multiple of 32). */
static inline void bf16_ecc_heal_row_format(uint16_t *row, size_t n_weights, bf16_ecc_stats_t *st,
                                            bf16_ecc_rect_format_t format) {
    bf16_ecc_stats_t acc = { 0u, 0u, 0u, 0u };
    for (size_t b = 0u; b + 32u <= n_weights; b += 32u) {
        bf16_ecc_status_t r0 = bf16_ecc_heal_block_format(&row[b], &row[b + 16u], NULL, NULL, format);
        bf16_ecc_status_t r1 = bf16_ecc_heal_block_format(&row[b + 16u], &row[b], NULL, NULL, format);
        if (r0 == BF16_ECC_CLEAN) acc.clean++;
        else if (r0 == BF16_ECC_REPAIRED) acc.repaired++;
        else if (r0 == BF16_ECC_MULTI_DETECTED) acc.multi_detected++;
        else acc.parity_corrupt++;

        if (r1 == BF16_ECC_CLEAN) acc.clean++;
        else if (r1 == BF16_ECC_REPAIRED) acc.repaired++;
        else if (r1 == BF16_ECC_MULTI_DETECTED) acc.multi_detected++;
        else acc.parity_corrupt++;
    }
    if (st) *st = acc;
}

static inline void bf16_ecc_heal_row(uint16_t *row, size_t n_weights, bf16_ecc_stats_t *st) {
    bf16_ecc_heal_row_format(row, n_weights, st, BF16_ECC_RECT_LEGACY);
}

#ifdef __cplusplus
}
#endif

#endif /* BF16_SECDED_INPLACE_H */
