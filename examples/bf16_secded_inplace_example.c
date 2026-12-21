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
#include "tier_gemv.h"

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


/* Independent exhaustive replay of the opt-in format, with the existing
 * decoder and actual codewords. No change to the legacy encoding above. */
static int balanced_check(const uint16_t *orig) {
    uint16_t row[32], legacy[32], work[32];
    memcpy(row, orig, sizeof row);
    memcpy(legacy, orig, sizeof legacy);
    bf16_ecc_encode_row_format(row, 32, BF16_ECC_RECT_BALANCED);
    bf16_ecc_encode_row(legacy, 32);
    int ok = 1, rect = 0, columns = 0;
    for (unsigned i = 0; i < 14; ++i) for (unsigned j = i+1; j < 14; ++j) {
        unsigned n = 0;
        for (unsigned k = 0; k < 16; ++k) {
            unsigned mask = BF16_ECC_BALANCED_MASK[k];
            n += ((mask >> i) ^ (mask >> j)) & 1u;
        }
        columns += n == 8u;
        rect += (int)(n * (16u-n));
    }
    ok &= line(columns == 91 && rect == 5824,
               "balanced format attains the one-bit rectangle upper bound: 5,824 of 10,920");
    memcpy(work, row, sizeof work);
    ok &= line(bf16_ecc_heal_block(work, work+16, NULL, NULL) == BF16_ECC_PARITY_CORRUPT
               && memcmp(work, row, sizeof work) == 0, "legacy reader refuses clean balanced code without mutation");
    memcpy(work, legacy, sizeof work);
    ok &= line(bf16_ecc_heal_block_format(work, work+16, NULL, NULL, BF16_ECC_RECT_BALANCED) == BF16_ECC_PARITY_CORRUPT
               && memcmp(work, legacy, sizeof work) == 0, "balanced reader refuses clean legacy code without mutation");
    bf16_ecc_stats_t st;
    memcpy(work, row, sizeof work);
    bf16_ecc_heal_row_format(work, 32, &st, BF16_ECC_RECT_BALANCED);
    ok &= line(st.clean == 2 && memcmp(work, row, sizeof work) == 0, "balanced row is clean");
    unsigned fixed=0, pair_flag=0, triple_flag=0, triple_wrong=0, triple_other=0;
    for (unsigned a=0; a<224; ++a) {
        memcpy(work,row,sizeof work);
        work[a/14] ^= (uint16_t)(1u << (2+a%14));
        if (bf16_ecc_heal_block_format(work,work+16,NULL,NULL,BF16_ECC_RECT_BALANCED)==BF16_ECC_REPAIRED
            && memcmp(work,row,sizeof work)==0) ++fixed;
        for (unsigned b=a+1; b<224; ++b) {
            memcpy(work,row,sizeof work);
            work[a/14] ^= (uint16_t)(1u << (2+a%14));
            work[b/14] ^= (uint16_t)(1u << (2+b%14));
            pair_flag += bf16_ecc_heal_block_format(work,work+16,NULL,NULL,BF16_ECC_RECT_BALANCED)==BF16_ECC_MULTI_DETECTED;
            for (unsigned c=b+1; c<224; ++c) {
                memcpy(work,row,sizeof work);
                work[a/14] ^= (uint16_t)(1u << (2+a%14));
                work[b/14] ^= (uint16_t)(1u << (2+b%14));
                work[c/14] ^= (uint16_t)(1u << (2+c%14));
                bf16_ecc_status_t z=bf16_ecc_heal_block_format(work,work+16,NULL,NULL,BF16_ECC_RECT_BALANCED);
                if (z==BF16_ECC_MULTI_DETECTED) ++triple_flag;
                else if (z==BF16_ECC_REPAIRED) ++triple_wrong;
                else ++triple_other;
            }
        }
    }
    printf("balanced: %u singles fixed, %u pairs flagged, %u triples flagged, %u triples miscorrected, %u other\n",fixed,pair_flag,triple_flag,triple_wrong,triple_other);
    ok &= line(fixed==224 && pair_flag==24976 && triple_flag==1827840 && triple_wrong==20384 && triple_other==0,
               "balanced format exhausts all single, double and triple protected-bit faults");
    /* Verify both blocks' row operation and range-assisted repair. */
    memcpy(work,row,sizeof work);
    work[3]^=0x4000u; work[25]^=0x0100u;
    bf16_ecc_heal_row_format(work,32,&st,BF16_ECC_RECT_BALANCED);
    ok &= line(st.repaired==2 && memcmp(work,row,sizeof work)==0,"balanced row repairs one fault per block");
    memcpy(work,row,sizeof work); work[3]=0x7FC0u;
    ok &= line(bf16_ecc_heal_block_ranged_format(work,work+16,112u,127u,NULL,NULL,BF16_ECC_RECT_BALANCED)==BF16_ECC_REPAIRED
               && ((work[3]^row[3])&0xFFFCu)==0,"balanced range-assisted repair restores upper bits");
    return ok;
}

/* The first two record bits are the XOR of the partner's bits 2 and 3
 * in their respective columns. A single word sets them independently. */
static int encoding_boundaries(bf16_ecc_rect_format_t format) {
    for (uint32_t word = 0; word <= UINT16_MAX; ++word) {
        for (uint16_t low = 0; low < 4; ++low) {
            uint16_t pair[32] = {0};
            pair[0] = (uint16_t)word;
            pair[16] = (uint16_t)(low << 2);
            bf16_ecc_encode_row_format(pair, 32, format);
            if (pair[0] != ((word & 0xFFFCu) | low)) return 0;
        }
    }
    return 1;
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
    all &= line(encoding_boundaries(BF16_ECC_RECT_LEGACY) && encoding_boundaries(BF16_ECC_RECT_BALANCED),
                "every BF16 word admits all four low-bit settings in either format, including zero and infinity");
    /* Only column zero contributes to these scores. Column 16 still
     * contributes to the stored low bits of column zero in its own row. */
    const uint32_t input[32] = {0x3F800000u};
    const uint16_t bases[] = {0, 0x3F80u};
    int reversed = 0;
    for (size_t i = 0; i < 2; ++i) {
        uint16_t matrix[64] = {0};
        matrix[0] = (uint16_t)(bases[i] + 1);
        matrix[32] = bases[i];
        matrix[32 + 16] = 0x000Cu;
        size_t before, after;
        if (tier_gemv_best_row_bits(matrix, 2, 32, input, NULL, 2, &before) != TG_OK) return 1;
        bf16_ecc_encode_row(matrix, 32);
        bf16_ecc_encode_row(matrix + 32, 32);
        if (tier_gemv_best_row_bits(matrix, 2, 32, input, NULL, 2, &after) != TG_OK) return 1;
        reversed += before == 0 && after == 1;
    }
    all &= line(reversed == 2, "encoding reverses the exact winning row at both zero and one");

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

    /* ---- A whole weight overwritten: NaN, infinity, huge, tiny -------------- */
    /* The weights here have exponent fields 112..127. A weight overwritten whole
     * lands outside that range; with the range known, the column parity gives its
     * change, and the repair is kept only if the whole stored code then matches. */
    static const uint16_t over[6] = { 0x7FC0u, 0x7F80u, 0xFF80u, 0x7149u, 0x7F7Fu, 0x0D80u };  /* NaN, +inf, -inf, ~1e30, max, 2^-100 */
    int plain_flagged = 0, word_fixed = 0, partner_flagged = 0;
    for (int k = 0; k < 16; ++k) for (int v = 0; v < 6; ++v) {
        memcpy(work, row, sizeof work);
        work[32 + k] = over[v];
        uint16_t keep[64]; memcpy(keep, work, sizeof keep);
        plain_flagged += bf16_ecc_heal_block(&keep[32], &keep[48], NULL, NULL) == BF16_ECC_MULTI_DETECTED;
        uint32_t pos = 99; uint16_t mask = 0;
        if (bf16_ecc_heal_block_ranged(&work[32], &work[48], 112u, 127u, &pos, &mask) == BF16_ECC_REPAIRED
                && pos == (uint32_t)k && ((work[32 + k] ^ row[32 + k]) & 0xFFFCu) == 0) word_fixed++;
        int same_code = (over[v] & 3u) == (row[32 + k] & 3u);
        bf16_ecc_status_t expected = same_code ? BF16_ECC_CLEAN : BF16_ECC_PARITY_CORRUPT;
        partner_flagged += bf16_ecc_heal_block(&work[48], &work[32], NULL, NULL) == expected
                           && (work[32 + k] & 3u) == (over[v] & 3u)
                           && memcmp(work + 48, row + 48, 16 * sizeof *row) == 0;
    }
    printf("one weight overwritten whole, 16 positions x 6 values: plain decoding flags %d of 96; with the range 112..127 known, %d of 96 repaired in their upper 14 bits\n",
           plain_flagged, word_fixed);
    all &= line(plain_flagged == 96 && word_fixed == 96,
                "a NaN, an infinity, a huge or a tiny value written over one weight is repaired exactly in its upper 14 bits");
    all &= line(partner_flagged == 96,
                "its two low bits, which hold the partner's code, are not repaired: the partner reports a corrupt code where they changed");

    /* The edges: the same overwrite with a second weight also damaged. */
    long odd_cases = 0, odd_refused = 0, even_cases = 0, even_refused = 0, even_wrong = 0;
    for (int k = 0; k < 16; ++k) for (int j = 0; j < 16; ++j) if (j != k)
        for (int a = 2; a < 16; ++a) for (int b = a; b < 16; ++b) {
            memcpy(work, row, 64 * sizeof work[0]);
            work[32 + k] = 0x7FC0u;
            uint16_t flip = (uint16_t)((1u << a) | (1u << b));     /* a == b: one bit; else two */
            work[32 + j] ^= flip;
            if (((work[32 + j] >> 7) & 0xFFu) < 112u || ((work[32 + j] >> 7) & 0xFFu) > 127u) continue;  /* keep j in range */
            bf16_ecc_status_t s = bf16_ecc_heal_block_ranged(&work[32], &work[48], 112u, 127u, NULL, NULL);
            if (a == b) { odd_cases++; odd_refused += s == BF16_ECC_MULTI_DETECTED; }
            else { even_cases++; even_refused += s == BF16_ECC_MULTI_DETECTED; even_wrong += s == BF16_ECC_REPAIRED; }
        }
    printf("overwrite plus one flipped bit in another in-range weight: %ld of %ld refused; plus two flipped bits: %ld of %ld refused, %ld \"repaired\" wrongly\n",
           odd_refused, odd_cases, even_refused, even_cases, even_wrong);
    all &= line(odd_refused == odd_cases,
                "with one more flipped bit elsewhere the whole-code check refuses the repair every time");
    all &= line(even_wrong > 0 && even_refused + even_wrong == even_cases,
                "with two more flipped bits in one other weight some repairs pass the check and are wrong: an even change moves no parity");

    all &= balanced_check(orig);
    printf("%s\n", all ? "PASS  every line above holds."
                       : "FAIL  a line above is BROKEN.");
    return all ? 0 : 1;
}
