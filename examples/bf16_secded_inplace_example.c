/*
 * bf16_secded_inplace_example.c -- the smallest program that uses
 * bf16_secded_inplace.h, and the run behind every line of
 * docs/bf16_secded_inplace.md.
 *
 *   cc -std=c99 -O2 -Wall -Wextra -Werror -Iinclude -o bf16_secded_inplace_example \
 *      examples/bf16_secded_inplace_example.c && ./bf16_secded_inplace_example
 *
 * It protects a row of bfloat16 weights in place, then damages it every way
 * one, two or three bits can be damaged inside one 16-weight block and counts what
 * the header does with each. It also measures what protection costs: the
 * code is stored in the two lowest mantissa bits of every weight, so
 * encoding changes the weights. It exits 0 only if every line holds.
 */
#include <stdio.h>
#include <string.h>

#include "bf16_secded_inplace.h"

enum { K = 576, TAIL = 10 };

static uint64_t state = 0x9E3779B97F4A7C15ULL;
static uint64_t next(void) {            /* xorshift64, fixed seed */
    state ^= state << 13; state ^= state >> 7; state ^= state << 17;
    return state;
}
static uint16_t weight(void) {
    uint64_t r = next();
    return (uint16_t)(((r & 1u) << 15) | ((112u + ((r >> 1) & 15u)) << 7) | ((r >> 8) & 0x7Fu));
}
static int line(int ok, const char *what) {
    printf("  %s  %s\n", ok ? "ok    " : "BROKEN", what);
    return ok;
}

int main(void) {
    static uint16_t orig[K + TAIL], row[K + TAIL], work[K + TAIL];
    int all = 1;
    for (int j = 0; j < K + TAIL; ++j) orig[j] = weight();

    /* ---- What protection costs -------------------------------------------- */
    memcpy(row, orig, sizeof row);
    bf16_ecc_encode_row(row, K + TAIL);
    int changed = 0, upper_changed = 0, tail_changed = 0;
    double worst = 0.0, sum = 0.0;
    for (int j = 0; j < K + TAIL; ++j) {
        if (row[j] == orig[j]) continue;
        if (j >= K) { tail_changed++; continue; }
        changed++;
        if ((row[j] ^ orig[j]) & 0xFFFCu) upper_changed++;
        int m0 = orig[j] & 0x7F, m1 = row[j] & 0x7F;
        double rel = (double)(m1 > m0 ? m1 - m0 : m0 - m1) / (128.0 + m0);
        if (rel > worst) worst = rel;
        sum += rel;
    }
    printf("encoding changed %d of %d weights; mean relative change %.3f%%, largest %.3f%%; bytes added: 0\n",
           changed, K, 100.0 * sum / K, 100.0 * worst);
    all &= line(changed > 0 && upper_changed == 0,
                "encoding rewrites the two lowest mantissa bits of each weight and leaves the upper 14 bits alone");
    all &= line(worst <= 3.0 / 128.0 + 1e-12 && worst > 1.0 / 128.0,
                "the largest change to a weight is more than one part in 128 and at most three");
    all &= line(tail_changed == 0,
                "the last 10 weights of a 586-weight row, past the final pair of blocks, are not touched");

    bf16_ecc_stats_t st;
    memcpy(work, row, sizeof work);
    bf16_ecc_heal_row(work, K, &st);
    all &= line(st.clean == K / 16 && st.repaired + st.multi_detected + st.parity_corrupt == 0
                    && memcmp(work, row, sizeof work) == 0,
                "an undamaged encoded row reports every block clean and is not modified");

    /* ---- Every single-bit fault in the protected bits of one block --------- */
    int fixed = 0;
    for (int k = 0; k < 16; ++k) for (int b = 2; b < 16; ++b) {
        memcpy(work, row, sizeof work);
        work[32 + k] ^= (uint16_t)(1u << b);
        uint32_t pos = 99; uint16_t mask = 0;
        if (bf16_ecc_heal_block(&work[32], &work[48], &pos, &mask) == BF16_ECC_REPAIRED
                && pos == (uint32_t)k && mask == (uint16_t)(1u << b)
                && memcmp(work, row, sizeof work) == 0) fixed++;
    }
    printf("single-bit faults in bits 15..2 of one block: %d of 224 repaired exactly\n", fixed);
    all &= line(fixed == 224, "every one of the 224 single-bit faults is located and repaired bit for bit");

    /* ---- Every two-bit fault in the protected bits of one block ------------ */
    int pairs = 0, detected = 0, miscorrected = 0, missed = 0;
    for (int p = 0; p < 224; ++p) for (int q = p + 1; q < 224; ++q) {
        memcpy(work, row, 64 * sizeof work[0]);
        work[32 + p / 14] ^= (uint16_t)(1u << (2 + p % 14));
        work[32 + q / 14] ^= (uint16_t)(1u << (2 + q % 14));
        bf16_ecc_status_t r = bf16_ecc_heal_block(&work[32], &work[48], NULL, NULL);
        pairs++;
        if (r == BF16_ECC_MULTI_DETECTED) detected++;
        else if (r == BF16_ECC_REPAIRED) miscorrected++;
        else missed++;
    }
    printf("two-bit faults in one block: %d pairs; %d flagged, %d wrongly \"repaired\", %d not noticed\n",
           pairs, detected, miscorrected, missed);
    all &= line(pairs == 24976 && detected == pairs,
                "all 24,976 two-bit faults are flagged and none is miscorrected");

    /* ---- Every three-bit fault in the protected bits of one block ---------- */
    /* Beyond two bits the code no longer guarantees detection, and no code of
     * distance 4 can: two flips in one weight and one in another at one of the
     * same bit positions differ from a single flip by a 2x2 rectangle of bits,
     * which leaves every row and column parity as one flip would. The decoder
     * then "repairs" a bit that was never flipped, unless the rectangle bit
     * (bit 31 of the code) sees the rectangle. */
    long triples = 0, t_flagged = 0, t_wrong = 0, t_missed = 0;
    for (int p = 0; p < 224; ++p) for (int q = p + 1; q < 224; ++q) for (int r = q + 1; r < 224; ++r) {
        memcpy(work, row, 64 * sizeof work[0]);
        work[32 + p / 14] ^= (uint16_t)(1u << (2 + p % 14));
        work[32 + q / 14] ^= (uint16_t)(1u << (2 + q % 14));
        work[32 + r / 14] ^= (uint16_t)(1u << (2 + r % 14));
        bf16_ecc_status_t s = bf16_ecc_heal_block(&work[32], &work[48], NULL, NULL);
        triples++;
        if (s == BF16_ECC_MULTI_DETECTED) t_flagged++;
        else if (s == BF16_ECC_REPAIRED) t_wrong++;
        else t_missed++;
    }
    printf("three-bit faults in one block: %ld triples; %ld flagged, %ld wrongly \"repaired\", %ld not noticed\n",
           triples, t_flagged, t_wrong, t_missed);
    all &= line(triples == 1848224 && t_missed == 0 && t_wrong == 31136 && t_flagged + t_wrong == triples,
                "every three-bit fault is noticed, but 31,136 of them (two flips in one weight, one in another at a shared bit) are \"repaired\" wrongly");
    /* The rectangle bit's share: of those 43,680 shaped faults, the ones whose two
     * weights differ in index parity and whose two bits differ in position parity
     * are refused. Counted here directly from the shape, as the twin of the line above. */
    long shaped = 0, refusable = 0;
    for (int a = 0; a < 16; ++a) for (int b = 0; b < 16; ++b) if (a != b)
        for (int i = 0; i < 14; ++i) for (int j = 0; j < 14; ++j) if (i != j) {
            /* weight a flips bits i and j, weight b flips bit j: read as one flip at (b, i) */
            shaped++;
            if (((a ^ b) & 1) && ((i ^ j) & 1)) refusable++;
        }
    printf("  of the %ld triples of that shape, %ld put their rectangle across odd and even on both sides, and the rectangle bit refuses them\n",
           shaped, refusable);
    all &= line(shaped == 43680 && shaped - refusable == 31136,
                "the reserved bit, now a rectangle check, refuses 12,544 of the 43,680; the rest differ from one flip by a rectangle it cannot see");

    /* ---- A fault in the two low bits, where the partner's code lives -------- */
    memcpy(work, row, sizeof work);
    work[32 + 5] ^= 0x0001u;                    /* a bit of the code that protects block 48..63 */
    bf16_ecc_status_t own = bf16_ecc_heal_block(&work[32], &work[48], NULL, NULL);
    bf16_ecc_status_t other = bf16_ecc_heal_block(&work[48], &work[32], NULL, NULL);
    all &= line(own == BF16_ECC_CLEAN && other == BF16_ECC_PARITY_CORRUPT && work[32 + 5] != row[32 + 5],
                "a flipped low bit is reported as a corrupt code for the partner block, and is not repaired");

    /* ---- One fault in each block of a pair ---------------------------------- */
    memcpy(work, row, sizeof work);
    work[32 + 3] ^= 0x4000u;
    work[48 + 9] ^= 0x0100u;
    bf16_ecc_heal_row(work, K, &st);
    all &= line(st.repaired == 2 && memcmp(work, row, sizeof work) == 0,
                "one fault in each block of a pair: both repaired");

    printf("%s\n", all ? "PASS  every line above holds."
                       : "FAIL  a line above is BROKEN.");
    return all ? 0 : 1;
}
