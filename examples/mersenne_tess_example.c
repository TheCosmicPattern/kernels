/*
 * mersenne_tess_example.c -- the smallest program that uses mersenne_tess.h,
 * and the run behind every line of docs/mersenne_tess.md.
 *
 *   cc -std=c99 -O2 -Wall -Wextra -Werror -Iinclude -o mersenne_tess_example \
 *      examples/mersenne_tess_example.c && ./mersenne_tess_example
 *
 * Part 1 shows what the fingerprint is for: the fingerprint of two pieces
 * joined is computed from the two pieces' fingerprints, and one flipped bit
 * is found and bracketed. Part 2 runs the edges: the changes this fingerprint
 * cannot see, and the widths it must be given. It exits 0 only if every line
 * holds.
 */
#include <stdio.h>
#include <string.h>

#include "mersenne_tess.h"

enum { N = 4096 };

static uint64_t state = 0x9E3779B97F4A7C15ULL;
static uint8_t next_byte(void) {            /* xorshift64, fixed seed */
    state ^= state << 13; state ^= state >> 7; state ^= state << 17;
    return (uint8_t)(state >> 24);
}

static int line(int ok, const char *what) {
    printf("  %s  %s\n", ok ? "ok    " : "BROKEN", what);
    return ok;
}

int main(void) {
    static uint8_t a[N], b[N];
    static uint64_t cw_a[N], cw_b[N];
    static uint8_t tag_a[N], tag_b[N];
    static size_t end_a[N], end_b[N];
    static const int widths[3] = { 7, 31, 63 };
    int all = 1;

    for (int i = 0; i < N; ++i) a[i] = next_byte();

    /* ---- Part 1 ---------------------------------------------------------- */
    /* The fingerprint of a buffer equals the composition of its two halves',
     * at every split point tried, for each of three widths. */
    int law = 1;
    for (int wi = 0; wi < 3; ++wi) {
        int w = widths[wi];
        uint64_t whole = mtess_fold_bytes(a, N, w);
        for (size_t cut = 0; cut <= N; cut += 97) {
            uint64_t fa = mtess_fold_bytes(a, cut, w);
            uint64_t fb = mtess_fold_bytes(a + cut, N - cut, w);
            if (mtess_compose(fa, fb, (uint64_t)(N - cut), w) != whole) law = 0;
        }
    }
    all &= line(law, "F(a||b) = rotl(F(a), |b|) ^ F(b) at 43 split points, widths 7, 31 and 63");

    /* One flipped bit changes the fingerprint, and the level-0 comparison
     * brackets the byte it is in. */
    memcpy(b, a, N);
    const size_t hit = 2500;
    b[hit] ^= 0x10u;
    int w = 31;
    mtess_level_t la = { w, N, 0, cw_a, tag_a, end_a, 0 };
    mtess_level_t lb = { w, N, 0, cw_b, tag_b, end_b, 0 };
    la.n_ep = mtess_sieve_bytes(a, N, w, cw_a, tag_a, end_a, &la.tail);
    lb.n_ep = mtess_sieve_bytes(b, N, w, cw_b, tag_b, end_b, &lb.tail);
    size_t cmps = 0, lo = 0, hi = 0;
    int64_t at = mtess_localize(&la, 1, &lb, 1, &cmps, &lo, &hi);
    printf("one flipped bit at byte %zu: %zu spans in %d bytes; first differing span %lld covers bytes [%zu, %zu)\n",
           hit, la.n_ep, N, (long long)at, lo, hi);
    all &= line(mtess_fold_bytes(a, N, w) != mtess_fold_bytes(b, N, w)
                    && at >= 0 && lo <= hit && hit < hi,
                "one flipped bit changes the fingerprint and is bracketed by the span comparison");
    /* The same comparison at width 7, where spans close far more often. */
    mtess_level_t sa = { 7, N, 0, cw_a, tag_a, end_a, 0 };
    mtess_level_t sb = { 7, N, 0, cw_b, tag_b, end_b, 0 };
    sa.n_ep = mtess_sieve_bytes(a, N, 7, cw_a, tag_a, end_a, &sa.tail);
    sb.n_ep = mtess_sieve_bytes(b, N, 7, cw_b, tag_b, end_b, &sb.tail);
    size_t lo7 = 0, hi7 = 0, cmps7 = 0;
    int64_t at7 = mtess_localize(&sa, 1, &sb, 1, &cmps7, &lo7, &hi7);
    printf("the same flip at width 7: %zu spans; first differing span covers bytes [%zu, %zu), found in %zu comparisons\n",
           sa.n_ep, lo7, hi7, cmps7);
    all &= line(at7 >= 0 && lo7 <= hit && hit < hi7 && (hi7 - lo7) < (hi - lo),
                "at width 7 the bracket is narrower than at width 31, and still holds the flipped byte");
    la.n_ep = mtess_sieve_bytes(a, N, w, cw_a, tag_a, end_a, &la.tail);
    all &= line(mtess_localize(&la, 1, &la, 1, NULL, &lo, &hi) == -1,
                "a buffer compared with itself reports no difference");

    /* ---- Part 2: the edges ------------------------------------------------ */
    /* The fingerprint is linear over XOR, so two flips that land on the same
     * rotated position cancel. At width 31 that is the same bit, 31 bytes apart. */
    memcpy(b, a, N);
    b[1000] ^= 0x04u;
    b[1031] ^= 0x04u;
    all &= line(mtess_fold_bytes(a, N, 31) == mtess_fold_bytes(b, N, 31) && memcmp(a, b, N) != 0,
                "two flips of the same bit 31 bytes apart leave the width-31 fingerprint unchanged");
    all &= line(mtess_fold_bytes(a, N, 63) != mtess_fold_bytes(b, N, 63),
                "the same two flips are seen at width 63");

    /* At a width below 8 a byte is folded onto itself, so some single-byte
     * changes vanish: at width 7, bit 7 lands on bit 0. */
    memcpy(b, a, N);
    b[77] ^= 0x81u;
    all &= line(mtess_fold_bytes(a, N, 7) == mtess_fold_bytes(b, N, 7),
                "one byte changed by 0x81 leaves the width-7 fingerprint unchanged");
    all &= line(mtess_fold_bytes(a, N, 31) != mtess_fold_bytes(b, N, 31),
                "the same change is seen at width 31");

    /* The remainder is taken by folding bits, which is only a remainder for
     * a width of the form 2^r - 1. */
    int mod_ok = 1, non_mersenne_differs = 0;
    for (uint64_t k = 0; k < 200000u; k += 7u) {
        if ((uint64_t)mtess_mod_mersenne(k, 31) != k % 31u) mod_ok = 0;
        if ((uint64_t)mtess_mod_mersenne(k, 63) != k % 63u) mod_ok = 0;
        if ((uint64_t)mtess_mod_mersenne(k, 10) != k % 10u) non_mersenne_differs = 1;
    }
    all &= line(mod_ok, "the folded remainder equals k mod w for w = 31 and w = 63");
    all &= line(non_mersenne_differs, "for w = 10, which is not 2^r - 1, it does not: pass only such widths");

    printf("%s\n", all ? "PASS  every line above holds."
                       : "FAIL  a line above is BROKEN.");
    return all ? 0 : 1;
}
