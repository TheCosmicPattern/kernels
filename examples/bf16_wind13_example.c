/*
 * bf16_wind13_example.c -- the smallest program that uses bf16_wind13.h.
 *
 *   cc -std=c99 -O2 -Wall -Wextra -Werror -Iinclude -o bf16_wind13_example \
 *      examples/bf16_wind13_example.c && ./bf16_wind13_example
 *
 * It packs four rows of 576 bfloat16 weights at 13 bits each, reads the third
 * row back without touching the first two, and checks every bit. Then it
 * hands the packer a row it cannot pack -- one holding an exact zero beside
 * ordinary weights -- and checks that the packer says so and writes nothing.
 * It exits 0 only if both happen.
 *
 * The weights are generated here, not taken from a model: no model file is
 * needed to run this.
 */
#include <stdio.h>
#include <string.h>

#include "bf16_wind13.h"

enum { ROWS = 4, K = 576 };

static uint64_t state = 0x9E3779B97F4A7C15ULL;
static uint64_t next(void) {            /* xorshift64, fixed seed */
    state ^= state << 13; state ^= state >> 7; state ^= state << 17;
    return state;
}

/* One bfloat16 weight with its exponent field in [112, 127]: magnitudes
 * between about 3e-5 and 2, the shape of a trained row. */
static uint16_t weight(void) {
    uint64_t r = next();
    uint16_t sign = (uint16_t)(r & 1u);
    uint16_t expo = (uint16_t)(112u + ((r >> 1) & 15u));
    uint16_t mant = (uint16_t)((r >> 8) & 0x7Fu);
    return (uint16_t)((sign << 15) | (expo << 7) | mant);
}

int main(void) {
    static uint16_t rows[ROWS][K], back[K];
    static uint8_t packed[ROWS * (1 + (13 * K + 7) / 8)];
    const size_t stride = bf16_wind13_row_bytes(K);
    int ok = 1;

    for (int r = 0; r < ROWS; ++r) {
        for (int j = 0; j < K; ++j) rows[r][j] = weight();
        size_t wrote = 0;
        if (bf16_wind13_pack_row(rows[r], K, packed + (size_t)r * stride, stride, &wrote)
                != BF16_WIND13_OK || wrote != stride) ok = 0;
    }
    printf("row of %d weights: %zu bytes raw, %zu bytes packed (%.4f bits per weight)\n",
           K, sizeof rows[0], stride, 8.0 * (double)stride / K);

    /* Every row has the same packed size, so row 2 starts at 2 * stride. */
    if (bf16_wind13_unpack_row(packed + 2 * stride, stride, K, back) != BF16_WIND13_OK) ok = 0;
    int same = memcmp(back, rows[2], sizeof back) == 0;
    printf("row 2 read at byte offset %zu without reading rows 0 and 1: %s\n",
           2 * stride, same ? "every bit identical" : "MISMATCH");
    if (!same) ok = 0;

    /* A row the format cannot hold: an exact zero has exponent field 0, and
     * the other weights sit near 112, so the row spans more than 31. */
    static uint16_t sparse[K];
    static uint8_t out[1 + (13 * K + 7) / 8];
    memcpy(sparse, rows[0], sizeof sparse);
    sparse[7] = 0x0000u;
    memset(out, 0xAA, sizeof out);
    bf16_wind13_row_meta_t meta = bf16_wind13_measure_row(sparse, K);
    bf16_wind13_status_t st = bf16_wind13_pack_row(sparse, K, out, sizeof out, NULL);
    int untouched = 1;
    for (size_t i = 0; i < sizeof out; ++i) if (out[i] != 0xAA) untouched = 0;
    printf("row with one exact zero: exponent span %u, packer returned %d (%s), output %s\n",
           (unsigned)meta.span, (int)st,
           st == BF16_WIND13_ERR_SPAN_OVERFLOW ? "span overflow" : "UNEXPECTED",
           untouched ? "untouched" : "WRITTEN TO");
    if (st != BF16_WIND13_ERR_SPAN_OVERFLOW || !untouched) ok = 0;

    /* Buffers one byte short are refused in both directions. */
    int short_ok = bf16_wind13_pack_row(rows[0], K, out, stride - 1, NULL) == BF16_WIND13_ERR_BUF_TOO_SMALL
                && bf16_wind13_unpack_row(packed, stride - 1, K, back) == BF16_WIND13_ERR_BUF_TOO_SMALL;
    printf("buffers one byte short: %s\n", short_ok ? "refused by pack and by unpack" : "ACCEPTED");
    if (!short_ok) ok = 0;

    /* Infinities, NaNs, zeros and subnormals are carried like any other weight. */
    static uint16_t odd[K], odd_back[K];
    int odd_ok = 1;
    for (int pass = 0; pass < 2; ++pass) {
        uint16_t expo = pass ? 0x0000u : 0x7F80u;     /* exponent field 0, then 255 */
        for (int j = 0; j < K; ++j) odd[j] = (uint16_t)(expo | (j & 0x7F) | ((j & 1) << 15));
        odd_ok = odd_ok && bf16_wind13_pack_row(odd, K, out, sizeof out, NULL) == BF16_WIND13_OK
              && bf16_wind13_unpack_row(out, sizeof out, K, odd_back) == BF16_WIND13_OK
              && memcmp(odd, odd_back, sizeof odd) == 0;
    }
    printf("a row of infinities and NaNs, and a row of zeros and subnormals: %s\n",
           odd_ok ? "each read back bit for bit" : "MISMATCH");
    if (!odd_ok) ok = 0;

    printf("%s\n", ok ? "PASS  packed rows read back bit for bit; an unpackable row is refused whole."
                      : "FAIL  see the lines above.");
    return ok ? 0 : 1;
}
