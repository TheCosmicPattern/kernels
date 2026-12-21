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
 * cannot see, and the widths it must be given. Part 3 stacks levels of spans and
 * measures the walk down them against the flat scan of one level, at one width
 * throughout and with a wider width above the bottom level. It exits 0
 * only if every line holds.
 */
#include <stdio.h>
#include <stdlib.h>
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

/* ---- Part 3: many levels against one ------------------------------------ */
enum { SHARD = 1 << 18, MAXL = 48, FLIPS = 100 };

/* Level 0 closes spans over the bytes at width w0; each level above closes
 * spans over the level below it at width wu. Returns the number of levels. */
static int build_levels(const uint8_t *buf, size_t n, int w0, int wu, mtess_level_t *lv) {
    int nl = 0, w = w0;
    size_t k = n;
    const uint64_t *below = NULL;
    while (nl < MAXL && k > 1) {
        uint64_t *in = NULL;
        lv[nl].m = w; lv[nl].n_in = k;
        lv[nl].cw = malloc(k * sizeof(uint64_t));
        lv[nl].tag = malloc(k);
        lv[nl].end = malloc(k * sizeof(size_t));
        if (nl == 0) {
            lv[nl].n_ep = mtess_sieve_bytes(buf, k, w, lv[nl].cw, lv[nl].tag, lv[nl].end, &lv[nl].tail);
        } else {
            in = malloc(k * sizeof(uint64_t));
            mtess_ascent_deltas(below, k, w, in);
            lv[nl].n_ep = mtess_sieve_u64(in, k, w, lv[nl].cw, lv[nl].tag, lv[nl].end, &lv[nl].tail);
            free(in);
        }
        below = lv[nl].cw;
        nl++;
        w = wu;
        if (lv[nl - 1].n_ep >= k) break;        /* no longer getting shorter */
        k = lv[nl - 1].n_ep;
    }
    return nl;
}

static void free_levels(mtess_level_t *lv, int nl) {
    for (int l = 0; l < nl; ++l) { free(lv[l].cw); free(lv[l].tag); free(lv[l].end); }
}

typedef struct { int levels, held, missed, none, one_held, same_bracket; size_t cmps, one_cmps; } tally_t;

/* A final open span and a closed one can both leave tail == 0.
 * Make the observations with the real sieve, in both argument orders. */
static int short_record(const uint8_t *a, size_t n, const uint8_t *b, size_t k,
                        int width, int64_t index, size_t start, size_t stop) {
    /* Unused slots disagree deliberately. Only the reported spans count. */
    uint64_t ca[2] = {0}, cb[2] = {1,1};
    uint8_t ta[2] = {0}, tb[2] = {1,1};
    size_t ea[2] = {0}, eb[2] = {1,1}, lo = 99, hi = 99;
    mtess_level_t x = {width,n,0,ca,ta,ea,0}, y = {width,k,0,cb,tb,eb,0};
    x.n_ep = mtess_sieve_bytes(a,n,width,ca,ta,ea,&x.tail);
    y.n_ep = mtess_sieve_bytes(b,k,width,cb,tb,eb,&y.tail);
    return mtess_localize(&x,1,&y,1,NULL,&lo,&hi) == index && lo == start && hi == stop;
}

/* Reconstruct the whole fingerprint from the span values and actual lengths.
 * The unclosed suffix participates even when its value is zero. */
static uint64_t record_value(const mtess_level_t *r) {
    uint64_t whole = 0;
    size_t prev = 0;
    for (size_t j = 0; j < r->n_ep; ++j) {
        whole = mtess_compose(whole, r->cw[j], r->end[j] - prev, r->m);
        prev = r->end[j];
    }
    return mtess_compose(whole, r->tail, r->n_in - prev, r->m);
}

static int same_span_law(void) {
    uint8_t bytes[256], ta[256], tb[256];
    uint64_t words[256], wide[256], ca[256], cb[256];
    size_t ea[256], eb[256];
    for (size_t i = 0; i < 256; ++i) {
        bytes[i] = (uint8_t)i;
        words[i] = i;
        wide[i] = (UINT64_C(1) << (i % 64)) ^ i;
    }
    for (int w = 7; w <= 63; w = 2*w + 1) {
        uint64_t direct_wide = 0;
        for (size_t n = 0; n <= 256; ++n) {
            mtess_level_t a = {w,n,0,ca,ta,ea,0}, b = {w,n,0,cb,tb,eb,0};
            a.n_ep = mtess_sieve_bytes(bytes,n,w,ca,ta,ea,&a.tail);
            b.n_ep = mtess_sieve_u64(words,n,w,cb,tb,eb,&b.tail);
            if (a.n_ep != b.n_ep || a.tail != b.tail ||
                memcmp(ca,cb,a.n_ep*sizeof(*ca)) ||
                memcmp(ta,tb,a.n_ep*sizeof(*ta)) ||
                memcmp(ea,eb,a.n_ep*sizeof(*ea)) ||
                record_value(&a) != mtess_fold_bytes(bytes,n,w)) return 0;
            if (n) direct_wide = mtess_rotl1(direct_wide,w) ^ mtess_fold_in(wide[n-1],w);
            b.n_ep = mtess_sieve_u64(wide,n,w,cb,tb,eb,&b.tail);
            if (record_value(&b) != direct_wide) return 0;
        }
    }
    return 1;
}

static int boundary_cases(void) {
    const uint8_t zero[] = {1,0}, one[] = {1,1};
    int ok = 1;
    for (int w = 7; w <= 63; w = 2*w + 1) {
        /* One rotation per byte; against two zero bytes the changes are in
           different places, yet produce the same result at all supported widths. */
        const uint8_t earlier[] = {1,0}, later[] = {0,2};
        ok &= mtess_fold_bytes(earlier,2,w) == 2 && mtess_fold_bytes(later,2,w) == 2;
        ok &= short_record(zero,0,one,0,w,-1,0,0);
        ok &= short_record(zero,2,one,2,w,1,1,2);
        ok &= short_record(one,2,zero,2,w,1,1,2);
        ok &= short_record(zero,1,zero,2,w,1,1,1);
        ok &= short_record(zero,2,zero,1,w,1,1,2);
        ok &= short_record(zero+1,0,zero+1,1,w,0,0,0);
        ok &= short_record(zero+1,1,zero+1,0,w,0,0,1);
        for (unsigned x = 0; x < 256; ++x) {
            for (unsigned y = 0; y < 256; ++y) {
                uint8_t u = (uint8_t)x, v = (uint8_t)y;
                /* Independent byte comparison, allowing the known fold at 7. */
                int same = x == y || (w == 7 && (x ^ y) == 0x81u);
                ok &= short_record(&u,1,&v,1,w,same ? -1 : 0,0,1);
            }
        }
    }
    return ok;
}

static tally_t many_against_one(const uint8_t *a, uint8_t *b, int w0, int wu) {
    static mtess_level_t la[MAXL], lb[MAXL];
    tally_t t = {0};
    uint64_t pick = 0x2545F4914F6CDD1DULL;
    t.levels = build_levels(a, SHARD, w0, wu, la);
    for (int i = 0; i < FLIPS; ++i) {
        pick ^= pick << 13; pick ^= pick >> 7; pick ^= pick << 17;
        size_t hit = (size_t)(pick % SHARD);
        memcpy(b, a, SHARD);
        b[hit] ^= (uint8_t)(1u << ((pick >> 40) % 8));
        int nb = build_levels(b, SHARD, w0, wu, lb);
        size_t c = 0, lo = 0, hi = 0, c1 = 0, lo1 = 0, hi1 = 0;
        int64_t at = mtess_localize(la, t.levels, lb, nb, &c, &lo, &hi);
        int64_t at1 = mtess_localize(la, 1, lb, 1, &c1, &lo1, &hi1);
        if (at < 0) t.none++; else if (lo <= hit && hit < hi) t.held++; else t.missed++;
        if (at1 >= 0 && lo1 <= hit && hit < hi1) t.one_held++;
        if (at1 >= 0 && at == at1 && lo == lo1 && hi == hi1) t.same_bracket++;
        t.cmps += c; t.one_cmps += c1;
        free_levels(lb, nb);
    }
    free_levels(la, t.levels);
    return t;
}

int main(void) {
    static uint8_t a[N], b[N];
    static uint64_t cw_a[N], cw_b[N];
    static uint8_t tag_a[N], tag_b[N];
    static size_t end_a[N], end_b[N];
    int all = 1;

    for (int i = 0; i < N; ++i) a[i] = next_byte();

    /* ---- Part 1 ---------------------------------------------------------- */
    /* The fingerprint of a buffer equals the composition of its two halves',
     * at the sampled cuts, including an empty prefix and an empty suffix. */
    int law = 1;
    for (int w = 7; w <= 63; w = 2*w + 1) {
        uint64_t whole = mtess_fold_bytes(a, N, w);
        for (size_t cut = 0; cut <= N; cut += 97) {
            uint64_t fa = mtess_fold_bytes(a, cut, w);
            uint64_t fb = mtess_fold_bytes(a + cut, N - cut, w);
            if (mtess_compose(fa, fb, (uint64_t)(N - cut), w) != whole) law = 0;
        }
        law &= mtess_compose(whole, mtess_fold_bytes(a + N, 0, w), 0, w) == whole;
    }
    all &= line(law, "composition agrees at 44 split points including both ends, widths 7, 15, 31 and 63");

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
    all &= line(boundary_cases(),
                "262144 ordered byte comparisons and 28 suffix cases at widths 7, 15, 31 and 63");
    all &= line(same_span_law(),
                "1028 prefixes retain the same byte/word spans and recompose the fingerprint");
    /* A zero byte still occupies a rotating position. Check the order on
     * both sides of a gap, including the return after a complete period. */
    int order = 1;
    for (int width = 7; width <= 63; width = 2*width + 1) {
        uint8_t gap[127] = {1};
        for (int length = 1; length <= 2*width; ++length) {
            uint64_t expected = 1ULL << (length % width);
            order &= mtess_fold_bytes(gap, (size_t)length + 1, width) == expected;
            order &= mtess_compose(1,0,(size_t)length,width) == expected;
            order &= mtess_compose(0,1,1,width) == 1;
            gap[0] = 0;
            gap[length] = 1;
            order &= mtess_fold_bytes(gap, (size_t)length + 1, width) == 1;
            gap[length] = 0;
            gap[0] = 1;
        }
    }
    all &= line(order, "a single 1 before or after 232 zero runs agrees exactly at whole turns");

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

    /* ---- Part 3: many levels against one --------------------------------- */
    uint8_t *big = malloc(SHARD), *copy = malloc(SHARD);
    for (int i = 0; i < SHARD; ++i) big[i] = next_byte();
    tally_t t31 = many_against_one(big, copy, 31, 31), t7 = many_against_one(big, copy, 7, 7);
    /* The fix: keep width 7 at the bottom, where it makes the bracket narrow,
     * and give the levels above a wider fingerprint, where a 7-bit collision
     * hid the change. */
    tally_t t7_31 = many_against_one(big, copy, 7, 31), t7_15 = many_against_one(big, copy, 7, 15);
    printf("%d single flipped bits in a %d-byte shard, the flat scan of one level against the walk down many:\n", FLIPS, SHARD);
    printf("  width 31, %2d levels: many levels hold the flip %d of %d in %zu comparisons on average; the flat scan %d of %d in %zu\n",
           t31.levels, t31.held, FLIPS, t31.cmps / FLIPS, t31.one_held, FLIPS, t31.one_cmps / FLIPS);
    printf("  width  7, %2d levels: many levels hold the flip %d of %d, miss it %d times and report no difference %d times, in %zu comparisons on average; the flat scan %d of %d in %zu\n",
           t7.levels, t7.held, FLIPS, t7.missed, t7.none, t7.cmps / FLIPS, t7.one_held, FLIPS, t7.one_cmps / FLIPS);
    all &= line(t31.one_held == FLIPS && t7.one_held == FLIPS,
                "the flat scan of one level brackets the flipped byte every time, at both widths");
    all &= line(t31.held == FLIPS, "at width 31 the walk down many levels brackets it every time as well");
    all &= line(t7.missed + t7.none > 0,
                "at width 7 it does not: a 7-bit fingerprint can agree over a changed span, and the level below is then started past the change");
    printf("  width  7 below, 31 above, %2d levels: holds the flip %d of %d in %zu comparisons on average\n",
           t7_31.levels, t7_31.held, FLIPS, t7_31.cmps / FLIPS);
    printf("  width  7 below, 15 above, %2d levels: holds the flip %d of %d in %zu comparisons on average\n",
           t7_15.levels, t7_15.held, FLIPS, t7_15.cmps / FLIPS);
    all &= line(t7_31.held == FLIPS && t7_31.same_bracket == FLIPS && t7_31.cmps * 10 < t7.one_cmps,
                "width 7 below and 31 above: all 100 brackets equal the flat scan's, with fewer than a tenth of its comparisons");
    all &= line(t7_15.held == FLIPS && t7_15.same_bracket == FLIPS && t7_15.cmps * 100 < t7.one_cmps,
                "width 7 below and 15 above: all 100 brackets equal the flat scan's, with fewer than a hundredth of its comparisons");
    free(big); free(copy);
    printf("%s\n", all ? "PASS  every line above holds."
                       : "FAIL  a line above is BROKEN.");
    return all ? 0 : 1;
}
