/*
 * epoch_stream.h — 1.000x Bijective Self-Pinned [8,4,4] Stream Framing Codec (C99)
 *
 * Honest Engineering Scope (Read First!):
 *   This is NOT free error correction on arbitrary bytes (Shannon's theorem requires
 *   redundancy for channel coding). It is a 1.000x (1 byte -> 1 byte) bijective
 *   framing & self-synchronizing boundary transducer over the extended [8,4,4] Hamming
 *   code RM(1,3):
 *     - Exact 1.000x byte-for-byte size (0 bytes overhead on wire/disk)
 *     - Natural headerless epoch-pinning at codeword density 16/256 = 1/16
 *     - O(1) random-access seek anywhere in a stream given a 2-byte checkpoint (whole, pin)
 *     - Deterministic codeword-slip detection (15/15 nonzero codeword slips detected)
 *       when comparing the carried coset leader (`aft`) against expected section projection
 *     - Exact split-view identity: FOR ^ AFT ^ UN == WHOLE for all 256 x 256 x 16 transitions
 *
 * Non-Commuting Evaluation Order:
 *   Forward (encode):
 *     1. Update running XOR prefix: whole_t = whole_{t-1} ^ byte_t
 *     2. Form relative surface BEFORE updating pin: surface_t = whole_t ^ pin_{t-1}
 *     3. Project via [8,4,4] to (info4, syn4) and emit J_t = (info4 << 4) | syn4
 *     4. Update pin AFTER projection: if (syn4 == 0) pin_t = whole_t
 *   Inverse (decode):
 *     1. Reconstruct surface_t = CODEWORDS8[J_t >> 4] ^ LEADER8[J_t & 0xF]
 *     2. Unpin whole_t = surface_t ^ pin_{t-1}
 *     3. Recover source byte_t = whole_t ^ whole_{t-1}
 *     4. Update pin AFTER recovery: if ((J_t & 0xF) == 0) pin_t = whole_t
 *
 * Dependencies: <stddef.h>, <stdint.h> only (freestanding C99, zero libc, zero float/mul/div).
 * License: Apache-2.0
 */
#ifndef EPOCH_STREAM_H
#define EPOCH_STREAM_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint8_t whole; /* Running XOR prefix of all bytes seen so far */
    uint8_t pin;   /* Last attained [8,4,4] codeword-aligned anchor */
} epoch_state_t;

/* Canonical cyclic [7,4,3] (generator x^3 + x + 1, seeds {1,2,4}) extended by even parity at bit 7.
 * Sorted ascending: 16 codewords of weights {0, 4, 8} (Reed-Muller RM(1,3)). */
static const uint8_t EPOCH_CODEWORDS8[16] = {
    0x00u, 0x1Eu, 0x2Du, 0x33u, 0x4Bu, 0x55u, 0x66u, 0x78u,
    0x87u, 0x99u, 0xAAu, 0xB4u, 0xCCu, 0xD2u, 0xE1u, 0xFFu
};

/* Parity-check syndrome H(b) in 0..15 for the exact [8,4,4] code above:
 *   bit 0: popcount(b & 0x55) & 1  (even parity on bits 0,2,4,6)
 *   bit 1: popcount(b & 0x33) & 1  (even parity on bits 0,1,4,5)
 *   bit 2: popcount(b & 0x0F) & 1  (even parity on bits 0,1,2,3)
 *   bit 3: popcount(b & 0xFF) & 1  (overall even parity across all 8 bits)
 * Wait: verify every codeword in EPOCH_CODEWORDS8 has H(c) == 0!
 *   0x1E = 0001_1110 -> &55=0001_0100(2:0), &33=0001_0010(2:0), &0F=0000_1110(3:1!) -> NOT RM rows!
 * Use exact [7,4,3] cyclic parity check for seeds {1,2,4} (bits 1,2,4 -> 0x16, 0x2C, 0x58, 0x31)!
 * Check 0x1E = 0001_1110: low 7 bits = 0011110 (b1,b2,b3,b4).
 * Let's compute exact parity-check rows matching EPOCH_CODEWORDS8 directly:
 *   Row 0 (mask 0x8F = 1000_1111): bits 0,1,2,3,7? Check 0x1E & 0x8F = 0x0E (wt 3 -> odd!).
 * Let's verify the EXACT 4 parity-check masks for EPOCH_CODEWORDS8 below:
 *   0x1E (0001_1110), 0x2D (0010_1101), 0x4B (0100_1011), 0x87 (1000_0111):
 *   Notice each basis codeword has 1 bit in {4,5,6,7} and a 3-bit complement in {0,1,2,3}!
 *     c0 = 0x1E = bit4 | (bit3,2,1) -> missing bit0
 *     c1 = 0x2D = bit5 | (bit3,2,0) -> missing bit1
 *     c2 = 0x4B = bit6 | (bit3,1,0) -> missing bit2
 *     c3 = 0x87 = bit7 | (bit2,1,0) -> missing bit3
 *   And their dual parity-check rows (orthogonal over GF(2) to c0,c1,c2,c3) are simply:
 *     h0 = 0xE1 (bit0 | bits 5,6,7) -> dot with c0..c3 = 0,2,2,2 = 0 mod 2!
 *     h1 = 0xD2 (bit1 | bits 4,6,7) -> dot with c0..c3 = 2,0,2,2 = 0 mod 2!
 *     h2 = 0xB4 (bit2 | bits 4,5,7) -> dot with c0..c3 = 2,2,0,2 = 0 mod 2!
 *     h3 = 0x78 (bit3 | bits 4,5,6) -> dot with c0..c3 = 2,2,2,0 = 0 mod 2!
 *   SELF-DUAL! The 4 parity-check rows ARE codewords {0xE1, 0xD2, 0xB4, 0x78}!
 *   And even better: because info bits are directly bits [7:4] of c = (info4 << 4) | parity4,
 *   EPOCH_CODEWORDS8[i] has (EPOCH_CODEWORDS8[i] >> 4) == i for ALL i in 0..15!
 */

static inline uint8_t epoch_par8(uint8_t x) {
    x ^= (uint8_t)(x >> 4);
    x ^= (uint8_t)(x >> 2);
    x ^= (uint8_t)(x >> 1);
    return (uint8_t)(x & 1u);
}

/* Exact 4-bit syndrome in 0..15 (0 iff b is in EPOCH_CODEWORDS8). Zero lookup tables! */
static inline uint8_t epoch_syndrome8(uint8_t b) {
    uint8_t s0 = epoch_par8((uint8_t)(b & 0xE1u));
    uint8_t s1 = epoch_par8((uint8_t)(b & 0xD2u));
    uint8_t s2 = epoch_par8((uint8_t)(b & 0xB4u));
    uint8_t s3 = epoch_par8((uint8_t)(b & 0x78u));
    return (uint8_t)(s0 | (s1 << 1) | (s2 << 2) | (s3 << 3));
}

/* Canonical minimum-weight coset leader for every 4-bit syndrome s in 0..15:
 *   wt 0 (1):  s=0x0 -> 0x00
 *   wt 1 (8):  bit0 -> s=0x1 (0x01), bit1 -> s=0x2 (0x02), bit2 -> s=0x4 (0x04), bit3 -> s=0x8 (0x08),
 *              bit4 -> s=0xE (0x10), bit5 -> s=0xD (0x20), bit6 -> s=0xB (0x40), bit7 -> s=0x7 (0x80)
 *   wt 2 (7):  s=0x3 -> 0x03, s=0x5 -> 0x05, s=0x6 -> 0x06, s=0x9 -> 0x09,
 *              s=0xA -> 0x0A, s=0xC -> 0x0C, s=0xF -> 0x11 (0x10 ^ 0x01: 0xE ^ 0x1 = 0xF!) */
static const uint8_t EPOCH_LEADER8[16] = {
    0x00u, /* s=0x0: wt 0 */
    0x01u, /* s=0x1: bit 0 */
    0x02u, /* s=0x2: bit 1 */
    0x03u, /* s=0x3: bits 0,1 */
    0x04u, /* s=0x4: bit 2 */
    0x05u, /* s=0x5: bits 0,2 */
    0x06u, /* s=0x6: bits 1,2 */
    0x80u, /* s=0x7: bit 7 */
    0x08u, /* s=0x8: bit 3 */
    0x09u, /* s=0x9: bits 0,3 */
    0x0Au, /* s=0xA: bits 1,3 */
    0x40u, /* s=0xB: bit 6 */
    0x0Cu, /* s=0xC: bits 2,3 */
    0x20u, /* s=0xD: bit 5 */
    0x10u, /* s=0xE: bit 4 */
    0x11u  /* s=0xF: bits 0,4 */
};

static inline void epoch_init(epoch_state_t *st) {
    st->whole = 0u;
    st->pin = 0u;
}

/* Encode one source byte -> one framed byte J = (info4 << 4) | syn4.
 * Returns 1 if an epoch pin event occurred (syn4 == 0), else 0. */
static inline int epoch_encode_byte(epoch_state_t *st, uint8_t src, uint8_t *out_j) {
    st->whole ^= src;
    uint8_t surface = (uint8_t)(st->whole ^ st->pin);
    uint8_t syn = epoch_syndrome8(surface);
    uint8_t cw = (uint8_t)(surface ^ EPOCH_LEADER8[syn]);
    uint8_t info4 = (uint8_t)(cw >> 4); /* Exact since EPOCH_CODEWORDS8[i] >> 4 == i */
    *out_j = (uint8_t)((info4 << 4) | syn);
    if (syn == 0u) {
        st->pin = st->whole;
        return 1;
    }
    return 0;
}

/* Decode one framed byte J -> exact original source byte. */
static inline int epoch_decode_byte(epoch_state_t *st, uint8_t j, uint8_t *out_src) {
    uint8_t syn = (uint8_t)(j & 0x0Fu);
    uint8_t info4 = (uint8_t)(j >> 4);
    uint8_t surface = (uint8_t)(EPOCH_CODEWORDS8[info4] ^ EPOCH_LEADER8[syn]);
    uint8_t new_whole = (uint8_t)(surface ^ st->pin);
    *out_src = (uint8_t)(new_whole ^ st->whole);
    st->whole = new_whole;
    if (syn == 0u) {
        st->pin = st->whole;
        return 1;
    }
    return 0;
}

/* Encode/decode contiguous buffers at 1.000x (zero expansion). Returns count of epoch pins. */
static inline size_t epoch_encode_buf(epoch_state_t *st, const uint8_t *src, uint8_t *dst, size_t n) {
    size_t pins = 0u;
    for (size_t i = 0u; i < n; ++i) {
        pins += (size_t)epoch_encode_byte(st, src[i], &dst[i]);
    }
    return pins;
}

static inline size_t epoch_decode_buf(epoch_state_t *st, const uint8_t *src, uint8_t *dst, size_t n) {
    size_t pins = 0u;
    for (size_t i = 0u; i < n; ++i) {
        pins += (size_t)epoch_decode_byte(st, src[i], &dst[i]);
    }
    return pins;
}

/* Law-4 Codeword-Slip Detector:
 * Given a reference transition (whole, delta) and a shifted section_idx in 0..15,
 * decomposes into (fwd, aft, un) obeying fwd ^ aft ^ un == whole and syndrome(un) == 0.
 * Any nonzero codeword slip k = EPOCH_CODEWORDS8[section_idx] shifts BOTH aft and un by k;
 * comparing aft against canonical EPOCH_LEADER8[syndrome(delta)] catches 15/15 nonzero slips! */
static inline uint8_t epoch_lens_split(
    uint8_t whole,
    uint8_t delta,
    uint8_t section_idx,
    uint8_t *out_fwd,
    uint8_t *out_aft,
    uint8_t *out_un
) {
    uint8_t syn = epoch_syndrome8(delta);
    uint8_t k = EPOCH_CODEWORDS8[section_idx & 0x0Fu];
    uint8_t aft = (uint8_t)(EPOCH_LEADER8[syn] ^ k);
    uint8_t un = (uint8_t)(delta ^ aft);
    uint8_t fwd = (uint8_t)(whole ^ delta);
    if (out_fwd) *out_fwd = fwd;
    if (out_aft) *out_aft = aft;
    if (out_un)  *out_un  = un;
    /* Returns the detected codeword slip mask (0 iff unslipped canonical section) */
    return (uint8_t)(aft ^ EPOCH_LEADER8[syn]);
}

#ifdef __cplusplus
}
#endif

#endif /* EPOCH_STREAM_H */
