/*
 * bf16_wind13_example.c -- exercise row storage, direct access and accumulation.
 *
 *   cc -std=c99 -O2 -Wall -Wextra -Werror -Iinclude -o bf16_wind13_example \
 *      examples/bf16_wind13_example.c && ./bf16_wind13_example
 *
 * It packs four rows of 576 bfloat16 weights at 13 bits each, reads the third
 * row back without touching the first two, and checks every bit. Then it
 * hands the packer a row it cannot pack -- one holding an exact zero beside
 * ordinary weights -- and checks that the packer says so and writes nothing.
 * Last it adds packed rows into the 1 KiB carry-save accumulator and checks
 * every bucket against a sum formed independently. It exits 0 only if all of
 * these happen.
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

/* For one fixed base, the descriptor runs from 0 to 8191. Check each
 * wire bit directly so a matching error in pack and unpack cannot pass. */
static int check_wire_format(void) {
    enum { COUNT = 1u << 13 };
    static uint16_t words[COUNT], decoded[COUNT];
    static uint8_t frame[1 + COUNT * 13 / 8];

    for (unsigned base = 0; base < 256; base += 32) {
        for (unsigned d = 0; d < COUNT; ++d) {
            unsigned sign = d >> 12, exponent = base + ((d >> 7) & 31u);
            words[d] = (uint16_t)((sign << 15) | (exponent << 7) | (d & 127u));
        }
        size_t written = 0;
        if (bf16_wind13_pack_row(words, COUNT, frame, sizeof frame, &written) != BF16_WIND13_OK ||
            written != sizeof frame || frame[0] != base) return 0;

        for (unsigned d = 0; d < COUNT; ++d) {
            for (unsigned bit = 0; bit < 13; ++bit) {
                size_t offset = (size_t)d * 13 + bit;
                unsigned actual = (frame[1 + offset / 8] >> (offset % 8)) & 1u;
                if (actual != ((d >> bit) & 1u)) return 0;
            }
        }
        if (bf16_wind13_unpack_row(frame, written, COUNT, decoded) != BF16_WIND13_OK ||
            memcmp(words, decoded, sizeof words) != 0) return 0;
    }
    return 1;
}

/* All three one-word rows have relative exponent zero. Keep each base byte
 * to express their signed contributions in the same units (1/128 here). */
static int check_row_bases(void) {
    const uint16_t words[] = {0x3f80, 0xbf80, 0xc000}; /* +1, -1, -2 */
    uint64_t lut[128], planes[3][128] = {{0}};
    int units[3];
    const uint8_t positive = 0;
    for (unsigned m = 0; m < 128; ++m) lut[m] = 128u + m;
    for (unsigned r = 0; r < 3; ++r) {
        uint8_t frame[3];
        if (bf16_wind13_pack_row(&words[r], 1, frame, sizeof frame, NULL) != BF16_WIND13_OK ||
            bf16_wind13_accum_csa64(frame, sizeof frame, 1, lut, &positive, planes[r]) != BF16_WIND13_OK)
            return 0;
        if (frame[0] != (r == 2 ? 128u : 127u)) return 0;
        uint64_t plus = planes[r][0] + planes[r][1];
        uint64_t minus = planes[r][64] + planes[r][65];
        if (plus > 128 || minus > 128) return 0;
        units[r] = ((int)plus - (int)minus) * (1 << (frame[0] - 127));
    }
    return memcmp(planes[1], planes[2], sizeof planes[1]) == 0 &&
           units[0] == 128 && units[0] + units[1] == 0 && units[0] + units[2] == -128;
}

int main(void) {
    static uint16_t rows[ROWS][K], back[K];
    static uint8_t packed[ROWS * (1 + (13 * K + 7) / 8)];
    const size_t stride = bf16_wind13_row_bytes(K);
    int ok = 1;
    if (!check_wire_format()) {
        fputs("BF16 descriptor wire layout or reconstruction mismatch.\n", stderr);
        return 1;
    }
    puts("All 65,536 BF16 bit patterns match the wire layout and decode exactly.");
    if (!check_row_bases()) {
        fputs("Cross-row exponent alignment failed.\n", stderr);
        return 1;
    }
    puts("Identical negative bucket arrays: the base bytes distinguish 1 - 1 from 1 - 2.");
    /* An empty row, an absent nonempty row, and an observed signed zero all
       have zero-valued range fields. Only the absent nonempty row has no measurement. */
    {
        const uint16_t signed_zero = 0x8000u;
        if (!bf16_wind13_measure_row(NULL, 0).applicable ||
            bf16_wind13_measure_row(NULL, 1).applicable ||
            !bf16_wind13_measure_row(&signed_zero, 1).applicable) {
            fputs("Row measurement confused missing input, an empty row or signed zero.\n", stderr);
            return 1;
        }
    }
    /* Offset 31 and zero mantissa already encode powers of two of either
       sign. Three descriptors need five bytes plus the base. */
    {
        const uint16_t edge[] = {100u<<7, 131u<<7, 0x8000u | (131u<<7)};
        uint8_t frame[6];
        size_t written = 0;
        if (bf16_wind13_pack_row(edge, 3, frame, sizeof frame, &written) != BF16_WIND13_OK ||
            written != sizeof frame || frame[0] != 100 ||
            bf16_wind13_unpack_row(frame, written, 3, back) != BF16_WIND13_OK ||
            memcmp(edge, back, sizeof edge) != 0) return 1;
    }
    int sizes = bf16_wind13_row_bytes(SIZE_MAX) == 0;
    for (size_t k = 0; k < 4096; ++k)
        sizes &= bf16_wind13_row_bytes(k) == 1 + (13*k+7)/8;
    if (!sizes) ok = 0;
    printf("row sizes from 0 through 4095 agree; unrepresentable size refused: %s\n",
           sizes ? "yes" : "NO");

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
        uint16_t expo = pass ? 0x0000u : 0x7F80u;     /* exponent field 255, then 0 */
        for (int j = 0; j < K; ++j) odd[j] = (uint16_t)(expo | (j & 0x7F) | ((j & 1) << 15));
        odd_ok = odd_ok && bf16_wind13_pack_row(odd, K, out, sizeof out, NULL) == BF16_WIND13_OK
              && bf16_wind13_unpack_row(out, sizeof out, K, odd_back) == BF16_WIND13_OK
              && memcmp(odd, odd_back, sizeof odd) == 0;
    }
    printf("a row of infinities and NaNs, and a row of zeros and subnormals: %s\n",
           odd_ok ? "each read back bit for bit" : "MISMATCH");
    if (!odd_ok) ok = 0;

    /* Same signed zeros and mantissas, one step across the five-bit limit. */
    uint16_t boundary[] = {0x0000u, 0x8000u, 31u << 7};
    uint8_t frame[6], saved_frame[6];
    uint16_t decoded[3];
    int fits = bf16_wind13_pack_row(boundary, 3, frame, sizeof frame, NULL) == BF16_WIND13_OK
            && bf16_wind13_unpack_row(frame, sizeof frame, 3, decoded) == BF16_WIND13_OK
            && memcmp(decoded, boundary, sizeof boundary) == 0;
    memset(frame, 0xA5, sizeof frame);
    memcpy(saved_frame, frame, sizeof frame);
    boundary[2] = 32u << 7;
    int refused = bf16_wind13_pack_row(boundary, 3, frame, sizeof frame, NULL) == BF16_WIND13_ERR_SPAN_OVERFLOW
               && memcmp(frame, saved_frame, sizeof frame) == 0;
    printf("signed zeros beside a normal: %s\n", fits && refused
           ? "exponent 31 round-trips, exponent 32 is refused before writing" : "MISMATCH");
    if (!fits || !refused) ok = 0;

    /* The 1 KiB accumulator: a packed row added into 32 relative exponents x 2
     * sign faces of carry-save pairs, without unpacking. Each bucket's two words
     * must sum to the bucket's terms, formed here independently by plain
     * addition, as exact_dot_f40.h forms them: (128 + m) * q for a normal weight,
     * 2 * m * q for a subnormal, nothing for +-0. The table is built by additions
     * in the layout exact_col_build() gives. */
    static uint64_t lut[K * 128];
    static uint8_t act[K];
    static uint16_t arow[K];
    static uint8_t apacked[1 + (13 * K + 7) / 8];
    static uint64_t q[K];
    for (int j = 0; j < K; ++j) {
        q[j] = 1u + (next() & 0xFFFFFu);                 /* at most 2^20: no bucket can wrap */
        uint64_t cur = q[j] << 7;
        for (int m = 0; m < 128; ++m) { lut[(size_t)j * 128 + (size_t)m] = cur; cur += q[j]; }
        act[j] = (uint8_t)(next() & 1u);
    }
    int acc_rows = 0, acc_ok = 0, edge_differs = 0;
    for (int r = 0; r < 65; ++r) {
        for (int j = 0; j < K; ++j) {
            if (r < 64) arow[j] = weight();
            else {                                          /* zeros, subnormals, small normals */
                uint64_t x = next();
                uint16_t e = (uint16_t)(x % 3u == 0u ? 0u : (x >> 2) % 20u);
                uint16_t m = (uint16_t)((x >> 8) & 0x7Fu);
                if (x % 7u == 0u) { e = 0u; m = 0u; }
                arow[j] = (uint16_t)((((x >> 20) & 1u) << 15) | ((unsigned)e << 7) | m);
            }
        }
        if (bf16_wind13_pack_row(arow, K, apacked, sizeof apacked, NULL) != BF16_WIND13_OK) continue;
        uint64_t bk[128] = {0}, want[64] = {0}, naive[64] = {0};
        if (bf16_wind13_accum_csa64(apacked, sizeof apacked, K, lut, act, bk) != BF16_WIND13_OK) {
            fprintf(stderr, "Accumulator refused packed row %d.\n", r);
            return 1;
        }
        unsigned lo = apacked[0];
        for (int j = 0; j < K; ++j) {
            unsigned e = (arow[j] >> 7) & 0xFFu, m = arow[j] & 0x7Fu;
            unsigned b = ((((unsigned)(arow[j] >> 15) ^ act[j]) & 1u) << 5) | (e - lo);
            naive[b] += lut[(size_t)j * 128 + m];
            if ((arow[j] & 0x7FFFu) == 0u) continue;
            want[b] += e ? lut[(size_t)j * 128 + m] : (uint64_t)(2u * m) * q[j];
        }
        int same = 1;
        for (int b = 0; b < 64; ++b) if (bk[2 * b] + bk[2 * b + 1] != want[b]) same = 0;
        acc_rows++; acc_ok += same;
        if (r == 64) for (int b = 0; b < 64; ++b) if (naive[b] != want[b]) edge_differs = 1;
    }
    printf("the 1 KiB accumulator: %d of %d rows (the last of zeros, subnormals and small normals) give all 64 bucket sums exactly\n",
           acc_ok, acc_rows);
    printf("  reading exponent field 0 with an implicit leading one would change that last row's sums: %s\n",
           edge_differs ? "it would" : "NO DIFFERENCE");
    if (acc_ok != acc_rows || acc_rows != 65 || !edge_differs) ok = 0;

    printf("%s\n", ok ? "PASS  packed rows read back bit for bit; an unpackable row is refused whole."
                      : "FAIL  see the lines above.");
    return ok ? 0 : 1;
}
