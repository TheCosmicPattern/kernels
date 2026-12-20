/*
 * epoch_stream.h — byte stream framing with local decoding (C99)
 *
 *   Emits one byte per source byte. Every framed byte is admissible, so
 *   decoding cannot detect damage. A substitution affects at most that
 *   byte and its successor. See docs/epoch_stream.md for the proof.
 *   Future input/output depends on whole ^ pin. The previous framed byte
 *   supplies this residue, so random access needs no saved checkpoint.
 *   The existing two-byte state also retains the absolute XOR prefix.
 *
 * Sequential update:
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
    uint8_t pin;   /* Running prefix at the most recent zero-syndrome surface */
} epoch_state_t;

/* The [8,4,4] code: bits 0..6 hold a [7,4,3] Hamming code (not cyclic in this bit order) and bit 7
 * is their even parity. Sorted ascending: 16 codewords of weights {0, 4, 8}, RM(1,3) up to the order
 * of coordinates, with EPOCH_CODEWORDS8[i] >> 4 == i for every i. */
static const uint8_t EPOCH_CODEWORDS8[16] = {
    0x00u, 0x1Eu, 0x2Du, 0x33u, 0x4Bu, 0x55u, 0x66u, 0x78u,
    0x87u, 0x99u, 0xAAu, 0xB4u, 0xCCu, 0xD2u, 0xE1u, 0xFFu
};

/* Parity-check syndrome H(b) in 0..15 for the [8,4,4] code above. Each basis codeword has one bit
 * in {4,5,6,7} and three in {0,1,2,3} (0x1E, 0x2D, 0x4B, 0x87), so the four check rows are the
 * codewords 0xE1, 0xD2, 0xB4 and 0x78 (the code is self-dual), and EPOCH_CODEWORDS8[i] >> 4 == i
 * for every i. epoch_syndrome8() below reads b against those four rows. */

static inline uint8_t epoch_par8(uint8_t x) {
    x ^= (uint8_t)(x >> 4);
    x ^= (uint8_t)(x >> 2);
    x ^= (uint8_t)(x >> 1);
    return (uint8_t)(x & 1u);
}

/* Four check bits, zero exactly on the sixteen codewords. */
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
 *              s=0xA -> 0x0A, s=0xC -> 0x0C, s=0xF -> 0x11. */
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

/* Exact inverse of the framed-byte labelling. */
static inline uint8_t epoch_surface(uint8_t j) {
    return (uint8_t)(EPOCH_CODEWORDS8[j >> 4] ^ EPOCH_LEADER8[j & 15u]);
}

/* The only state needed by the next input/output. All zero-syndrome
 * frames leave residue zero, including nonzero codeword surfaces. */
static inline uint8_t epoch_residue_after(uint8_t j) {
    return (j & 15u) ? epoch_surface(j) : 0u;
}

/* Decode source position k from framed[k] and framed[k-1].
 * At k == 0 use previous = 0 for a stream begun with epoch_init().
 * Both bytes must belong to the original adjacent occurrences. */
static inline uint8_t epoch_decode_from_previous(uint8_t previous, uint8_t current) {
    return (uint8_t)(epoch_surface(current) ^ epoch_residue_after(previous));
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
    uint8_t surface = epoch_surface(j);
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

/* Compare a decomposition with its specified reference:
 * Given a reference transition (whole, delta) and a shifted section_idx in 0..15,
 * decomposes into (fwd, aft, un) obeying fwd ^ aft ^ un == whole and syndrome(un) == 0.
 * Any nonzero codeword slip k = EPOCH_CODEWORDS8[section_idx] shifts BOTH aft and un by k;
 * comparing aft with EPOCH_LEADER8[syndrome(delta)] returns that k.
 * This separate function does not inspect corruption of a framed stream. */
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
