/*
 * argmax_prescreen_example.c -- the smallest program that uses
 * argmax_prescreen.h, with tier_gemv.h to compare unrounded scores, and the
 * synthetic checks in docs/argmax_prescreen.md. The model measurements use
 * tools/measure_argmax.c.
 *
 *   cc -std=c99 -O2 -Wall -Wextra -Werror -Iinclude -o argmax_prescreen_example \
 *      examples/argmax_prescreen_example.c && ./argmax_prescreen_example
 *
 * A 4096 x 256 bfloat16 matrix is built the way an embedding is shaped: every
 * row a shared vector plus its own smaller part. For 300 inputs the prescreen
 * keeps a few rows; those are settled exactly, and the answer is compared with
 * the exact argmax over all 4096 rows. Then the edges: exact ties, an input
 * with zeros, a refused infinity, and the research version's rule (float32
 * sums, a fixed slack of 1e-5) on a matrix where that slack is too small. It
 * exits 0 only if every line holds.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "argmax_prescreen.h"
#include "tier_gemv.h"

enum { V = 4096, D = 256, QUERIES = 300, K1 = 113, K2 = 172 };   /* 44% and 67% of D, as in the research version */

static uint64_t state = 0x9E3779B97F4A7C15ULL;
static uint64_t next(void) { state ^= state << 13; state ^= state >> 7; state ^= state << 17; return state; }
static double unit(void) { return (double)(next() >> 11) * (1.0 / 9007199254740992.0) * 2.0 - 1.0; }

static uint16_t to_bf16(float f) {            /* round to nearest even */
    uint32_t u; memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}
static uint32_t f32_bits(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

static uint16_t W[V * D];
static double mean[D], cn2[V], wn[V], xd[D], p[V], rem[V];
static size_t ord[D];
static uint32_t cand[V];
static uint32_t X[D];

static int line(int ok, const char *what) { printf("  %s  %s\n", ok ? "ok    " : "BROKEN", what); return ok; }

/* The exact argmax over the given rows (all rows if rows == NULL); ties go to the lowest index. */
static size_t exact_argmax(const uint32_t *rows, size_t n) {
    if (rows && n == 1) return rows[0];
    size_t best;
    if (tier_gemv_best_row_bits(W, V, D, X, rows, n, &best) != TG_OK) exit(1);
    return best;
}

/* Load the original bit patterns at run time. A constant-folded
 * conversion can hide the loss of a subnormal at the processor. */
static int check_tiny_rows(void) {
    static const volatile uint16_t weights[][6] = {
        {1, 0, 0, 0, 0x0080, 0},       /* 2^-133 versus 2^-134 */
        {0x3380, 0, 0, 0, 0x3f80, 0}  /* 2^-150 versus 2^-149 */
    };
    static const volatile uint32_t inputs[][3] = {
        {0x3f800000u, 0x3b800000u, 0}, {0x00800000u, 1, 0}
    };
    for (size_t t = 0; t < 2; ++t) {
        for (unsigned neg = 0; neg < 2; ++neg) {
            uint16_t w[6];
            uint32_t bits[3], kept[2];
            float x[3];
            double mu[3], norm[2], rn[2], work[3], partial[2], rem[2];
            size_t order[3], n, exact;
            apre_table_t table;
            for (size_t i = 0; i < 6; ++i) w[i] = weights[t][i];
            for (size_t i = 0; i < 3; ++i) bits[i] = inputs[t][i] ^ (neg << 31);
            memcpy(x, bits, sizeof bits);
            if (apre_prepare(&table,w,2,3,mu,norm,rn) != APRE_OK ||
                apre_screen(&table,x,1,2,work,order,partial,rem,kept,&n,NULL) != APRE_OK ||
                tier_gemv_best_row_bits(w,2,3,bits,NULL,2,&exact) != TG_OK ||
                exact != (t ^ neg) || n != 1 || kept[0] != exact) return 0;
        }
    }
    return 1;
}

static int check_tiny_inputs(void) {
    int ok = check_tiny_rows();
#if defined(__aarch64__) && (defined(__GNUC__) || defined(__clang__))
    /* Exercise the failing hardware conversion in this test process
     * only. The library itself never changes the caller's settings. */
    uint64_t saved;
    __asm__ volatile ("mrs %0, fpcr" : "=r"(saved));
    __asm__ volatile ("msr fpcr, %0\nisb" :: "r"(saved | (1ULL << 24)) : "memory");
    ok &= check_tiny_rows();
    __asm__ volatile ("msr fpcr, %0\nisb" :: "r"(saved) : "memory");
#endif
    return ok;
}

/* Use exact, known winners. Agreement between two scans can hide a shared
 * rounding error. Both rows have score 1 apart from a single signed term. */
static int check_close_scores(void) {
    uint16_t w[] = {0x3f80, 0, 0, 0x3f80, 0x3f80, 0};
    uint32_t bits[3], kept[2], rev[] = {1, 0};
    double mu[3], norm[2], rownorm[2], work[3], partial[2], left[2];
    size_t order[3], n, pick;
    apre_table_t table;
#if SIZE_MAX > UINT32_MAX
    if (apre_prepare(&table, w, (size_t)UINT32_MAX + 2, 3, mu, norm, rownorm) != APRE_ERR_ARG)
        return 0;
#endif
    if (apre_prepare(&table, w, 2, 3, mu, norm, rownorm) != APRE_OK) return 0;
    for (int sign = -1; sign <= 1; ++sign) {
        float x[] = {1, sign * 0x1p-80f, 0};
        memcpy(bits, x, sizeof bits);
        size_t expected = sign > 0 ? 1 : 0;
        if (apre_screen(&table, x, 1, 2, work, order, partial, left, kept, &n, NULL) != APRE_OK ||
            n != 2 || kept[0] == kept[1]) return 0;
        const uint32_t *sets[] = {kept, rev, NULL};
        for (size_t k = 0; k < 3; ++k)
            if (tier_gemv_best_row_bits(w, 2, 3, bits, sets[k], 2, &pick) != TG_OK ||
                pick != expected) return 0;
    }
    enum { WIDTH = 1537 };
    static uint16_t wide[2 * WIDTH];
    static uint32_t input[WIDTH];
    wide[2 * WIDTH - 1] = 0x3f80;
    input[WIDTH - 1] = 0x3f800000u;
    return tier_gemv_best_row_bits(wide, 2, WIDTH, input, rev, 2, &pick) == TG_OK && pick == 1;
}

/* Scores are 1 + (2^-80 * offset), with offsets 0,i,j,i+j. Check the
 * winning labels, their indices in this ordering, and every retained tie. */
static int check_selection(const unsigned *labels, size_t n, const unsigned *cols,
                           int i, int j, unsigned *winners) {
    const int offset[] = {0, i, j, i+j};
    const float input[] = {1, i * 0x1p-80f, j * 0x1p-80f};
    uint16_t w[12];
    float x[3];
    uint32_t bits[3], kept[4];
    double mu[3], norm[4], rownorm[4], work[3], partial[4], left[4];
    size_t order[3], count, pick, first = 0;
    tg_i640_t scores[4];
    apre_table_t table;
    for (size_t c = 0; c < 3; ++c) {
        x[c] = input[cols[c]];
        bits[c] = f32_bits(x[c]);
    }
    for (size_t r = 0; r < n; ++r) {
        unsigned label = labels[r];
        for (size_t c = 0; c < 3; ++c) {
            unsigned col = cols[c];
            w[3*r+c] = (!col || (label & (1u << (col-1)))) ? 0x3f80u : 0u;
        }
        if (offset[label] > offset[labels[first]]) first = r;
        if (tier_gemv_exact_row_bits(w + 3*r, bits, 3, scores + r) != TG_OK ||
            tg_i640_to_f64_bits(scores + r) != (UINT64_C(1023) << 52)) return 0;
    }
    if (apre_prepare(&table, w, n, 3, mu, norm, rownorm) != APRE_OK ||
        apre_screen(&table, x, 1, 2, work, order, partial, left, kept, &count, NULL) != APRE_OK ||
        !count || count > n) return 0;
    unsigned present = 0;
    for (size_t k = 0; k < count; ++k) {
        if (kept[k] >= n || (present & (1u << kept[k]))) return 0;
        present |= 1u << kept[k];
    }
    if (tier_gemv_best_row_bits(w, n, 3, bits, kept, count, &pick) != TG_OK ||
        pick != first) return 0;
    *winners = 0;
    for (size_t r = 0; r < n; ++r) {
        int expected = offset[labels[r]] == offset[labels[first]];
        int actual = tg_i640_cmp(scores+r, scores+pick) == 0;
        if (actual != expected || (actual && !(present & (1u << r)))) return 0;
        if (actual) *winners |= 1u << labels[r];
    }
    return 1;
}

/* A bit at position w represents the entire tied set w. A smaller
 * selection missing w can report any of its own nonempty subsets. */
static int check_feedback(unsigned possible[16][16]) {
    unsigned empty = 0, unique = 0, safe = 0, fourth = 0;
    /* Relabel a member of the first report A, even if that report
     * is wrong. Ask ABC, ABD, ACD. Iterate every nonempty submask. */
    for (unsigned x = 1; x < 8; x += 2)
    for (unsigned y = 11; y; y = (y-1) & 11)
    for (unsigned z = 13; z; z = (z-1) & 13) {
        unsigned a = possible[7][x], b = possible[11][y], c = possible[13][z];
        unsigned live = (a & b) | (b & c) | (a & c);
        if (!live) { ++empty; continue; }
        unsigned common = 15;
        for (unsigned w = 1; w <= 15; ++w)
            if (live & (1u << w)) common &= w;
        if (common) ++safe;
        if (!(live & (live-1))) { ++unique; continue; }
        /* Never spend the error twice. If even one survivor fits
         * all three, we cannot assume a truthful fourth answer. */
        if (a & b & c) return 0;
        unsigned pair;
        for (pair = 1; pair < 15; ++pair) {
            unsigned rest = pair & (pair-1);
            if (!rest || (rest & (rest-1))) continue;
            unsigned r = pair;
            for (; r; r = (r-1) & pair) {
                unsigned left = live & possible[pair][r];
                if (left & (left-1)) break;
            }
            if (!r) break;
        }
        if (pair == 15) return 0;
        ++fourth;
    }
    return empty == 24 && unique == 96 && safe == 144 && fourth == 76;
}

/* Each trial can change the lower ranks. Enumerate its realizable
 * (local winners, full winners) pairs before joining trials on the latter. */
static int check_common_winners(void) {
    const unsigned pair[] = {3, 6, 5, 9};  /* AB, BC, CA, AD */
    unsigned possible[16][16] = {{0}};
    for (unsigned code = 0; code < 81; ++code) {
        unsigned level[3] = {0}, digits = code;
        for (unsigned i = 0; i < 4; ++i, digits /= 3)
            level[digits % 3] |= 1u << i;
        unsigned top = level[2] ? level[2] : (level[1] ? level[1] : level[0]);
        for (unsigned group = 1; group < 15; ++group) {
            int j = 2;
            while (!(level[j] & group)) --j;
            possible[group][level[j] & group] |= 1u << top;
        }
    }
    for (unsigned code = 0; code < 81; ++code) {
        unsigned digits = code, lost = 0, tied[4] = {0}, actual = ~0u;
        for (unsigned i = 0; i < 4; ++i, digits /= 3) {
            unsigned a = pair[i] & (0u - pair[i]);
            unsigned won = digits%3 == 0 ? a : (digits%3 == 1 ? pair[i]^a : pair[i]);
            lost |= pair[i] ^ won;
            if (won == pair[i]) tied[i] = won;
            actual &= possible[pair[i]][won];
        }
        unsigned predicted = 0;
        for (unsigned w = 1; w < 16; ++w) {
            if (w & lost) continue;
            /* A co-winner that lost elsewhere rules out its partners too. */
            unsigned i = 0;
            while (i < 4 && (!(w & tied[i]) || (w & tied[i]) == tied[i])) ++i;
            if (i == 4) predicted |= 1u << w;
        }
        if (predicted != actual) return 0;
    }
    return check_feedback(possible);
}

static int check_omissions(void) {
    static const unsigned cols[6][3] = {
        {0,1,2}, {0,2,1}, {1,0,2}, {1,2,0}, {2,0,1}, {2,1,0}
    };
    unsigned cases = 0, equal_cases = 0, seen[4][4][16][16] = {0};
    unsigned full[4][4][16][16] = {0}, ambiguous[4][4] = {0};
    unsigned shared_winners[16] = {0};
    for (int i = -2; i <= 2; ++i) for (int j = -2; j <= 2; ++j) {
        unsigned result[16] = {0};
        int small = i >= -1 && i <= 1 && j >= -1 && j <= 1;
        /* All 4 + 12 + 24 + 24 ordered selections without replacement. */
        for (unsigned n = 1; n <= 4; ++n) for (unsigned word = 0; word < (1u << (2*n)); ++word) {
            unsigned labels[4], mask = 0, r = 0;
            for (; r < n; ++r) {
                labels[r] = (word >> (2*r)) & 3u;
                if (mask & (1u << labels[r])) break;
                mask |= 1u << labels[r];
            }
            if (r < n) continue;
            for (unsigned c = 0; c < 6; ++c) {
                unsigned won;
                if (!check_selection(labels, n, cols[c], i, j, &won) ||
                    (result[mask] && result[mask] != won)) {
                    printf("  failed i=%d j=%d n=%u word=%u columns=%u\n", i,j,n,word,c);
                    return 0;
                }
                result[mask] = won;
                cases++;
                equal_cases += small;
            }
        }
        unsigned omit[4] = {result[14], result[13], result[11], result[7]};
        if (small) shared_winners[result[15]] = 1;
        if (j == -2 && (i == -1 || i == 1) &&
            (omit[0] != 2 || omit[1] != 1 || result[15] != (i > 0 ? 2u : 1u))) return 0;
        for (unsigned a = 0; a < 4; ++a) for (unsigned b = a+1; b < 4; ++b) {
            unsigned x = omit[a], y = omit[b];
            if (small && seen[a][b][x][y]++) return 0;
            unsigned previous = full[a][b][x][y];
            if (previous && previous != result[15]) ambiguous[a][b] = 1;
            full[a][b][x][y] = result[15];
            for (unsigned c = b+1; c < 4; ++c) {
                unsigned z = omit[c];
                if (((x & y) | (y & z) | (x & z)) != result[15]) return 0;
            }
        }
    }
    for (unsigned a = 0; a < 4; ++a) for (unsigned b = a+1; b < 4; ++b)
        if (ambiguous[a][b] != ((a ^ b) != 3u)) return 0;
    /* Release the shared equation D = B+C, retaining the same four ranges. */
    unsigned independent_winners[16] = {0};
    for (int b = -1; b <= 1; ++b) for (int c = -1; c <= 1; ++c)
        for (int d = -2; d <= 2; ++d) {
            int score[4] = {0, b, c, d}, best = 0;
            unsigned mask = 0;
            for (unsigned r = 1; r < 4; ++r)
                if (score[r] > best) best = score[r];
            for (unsigned r = 0; r < 4; ++r)
                if (score[r] == best) mask |= 1u << r;
            independent_winners[mask] = 1;
        }
    for (unsigned mask = 1; mask < 16; ++mask) {
        /* The diagonals are AD (1001) and BC (0110). A shared-input
         * maximum containing either diagonal must contain every corner. */
        int diagonal = (mask & 9u) == 9u || (mask & 6u) == 6u;
        if (!independent_winners[mask] || shared_winners[mask] != (unsigned)(!diagonal || mask == 15))
            return 0;
    }
    return cases == 9600 && equal_cases == 3456;
}

static void make_matrix(double common_scale, double own_scale) {
    double shared[D];
    for (int j = 0; j < D; ++j) shared[j] = unit() * common_scale;
    for (int v = 0; v < V; ++v)
        for (int j = 0; j < D; ++j) W[v * D + j] = to_bf16((float)(shared[j] + unit() * own_scale));
}

int main(void) {
    int all = 1;
    apre_table_t T;
    float x[D];
    all &= line(check_tiny_inputs(), "smallest BF16 weight and binary32 input decide both signed comparisons");
    all &= line(check_close_scores(), "signed gaps of 2^-80, exact ties and the deciding column 1537");
    all &= line(check_omissions(), "9600 selections and orders: every exact winner survives, including ties");
    all &= line(check_common_winners(), "81 pair reports and 196 triple histories with one possible error");

    /* ---- the prescreen against the exact argmax over every row --------------- */
    make_matrix(0.05, 0.02);
    if (!line(apre_prepare(&T, W, V, D, mean, cn2, wn) == APRE_OK, "a 4096 x 256 matrix prepared"))
        return 1;
    int agree = 0; size_t s1_sum = 0, s2_sum = 0, s3_sum = 0, s3_max = 0; uint64_t macs = 0, full = 0;
    for (int q = 0; q < QUERIES; ++q) {
        for (int j = 0; j < D; ++j) { double g = unit(); x[j] = (float)(g * g * g * 4.0); X[j] = f32_bits(x[j]); }
        size_t n = 0; apre_stats_t st;
        if (apre_screen(&T, x, K1, K2, xd, ord, p, rem, cand, &n, &st) != APRE_OK ||
            n == 0 || st.stage3_survivors != n || st.stage2_survivors < n ||
            st.stage1_survivors < st.stage2_survivors || st.macs_full != (uint64_t)V*D ||
            st.macs_screen == 0) {
            fprintf(stderr, "incomplete screening result for input %d\n", q);
            return 1;
        }
        size_t pick = exact_argmax(cand, n), truth = exact_argmax(NULL, V);
        agree += (pick == truth);
        s1_sum += st.stage1_survivors; s2_sum += st.stage2_survivors; s3_sum += n; if (n > s3_max) s3_max = n;
        macs += st.macs_screen + (n == 1 ? 0 : (uint64_t)n * D); full += st.macs_full;
    }
    printf("%d inputs: the rows kept and settled exactly give the exact argmax over all %d rows %d times\n", QUERIES, V, agree);
    printf("  rows kept on average: %.1f after stage 1, %.2f after stage 2, %.3f after stage 3 (at most %zu), sole survivors need no extra dot; products of a weight and an input: %.2f%% of the full product\n",
           (double)s1_sum / QUERIES, (double)s2_sum / QUERIES, (double)s3_sum / QUERIES,
           s3_max, 100.0 * (double)macs / (double)full);
    all &= line(agree == QUERIES, "the exact argmax is among the rows kept, every time, and settling them finds it");
    all &= line(macs * 2 < full, "and finding it took under half the products of the full matrix-vector product");

    /* ---- exact ties ---------------------------------------------------------- */
    for (int j = 0; j < D; ++j) { double g = unit(); x[j] = (float)(g * g * g * 4.0); X[j] = f32_bits(x[j]); }
    size_t truth = exact_argmax(NULL, V);
    size_t copy_a = truth == 17 ? 18 : 17;
    size_t copy_b = truth == V-1 ? V-2 : V-1;
    memcpy(W + copy_a * D, W + truth * D, D * sizeof W[0]);
    memcpy(W + copy_b * D, W + truth * D, D * sizeof W[0]);
    if (apre_prepare(&T, W, V, D, mean, cn2, wn) != APRE_OK) return 1;
    size_t n = 0;
    if (apre_screen(&T, x, K1, K2, xd, ord, p, rem, cand, &n, NULL) != APRE_OK) return 1;
    int has[3] = { 0, 0, 0 };
    for (size_t t = 0; t < n; ++t) { has[0] |= cand[t] == truth; has[1] |= cand[t] == copy_a; has[2] |= cand[t] == copy_b; }
    all &= line(has[0] && has[1] && has[2], "three rows with exactly the same score are all kept; the caller chooses among equals");

    /* ---- zeros in the input, and a refusal ------------------------------------ */
    for (int j = 0; j < D; ++j) { x[j] = (j % 3 == 0) ? 0.0f : (float)unit(); X[j] = f32_bits(x[j]); }
    if (apre_screen(&T, x, K1, K2, xd, ord, p, rem, cand, &n, NULL) != APRE_OK) return 1;
    all &= line(exact_argmax(cand, n) == exact_argmax(NULL, V), "an input that is zero in a third of its places: still the exact argmax");
    uint32_t inf = 0x7F800000u; memcpy(&x[5], &inf, 4);
    all &= line(apre_screen(&T, x, K1, K2, xd, ord, p, rem, cand, &n, NULL) == APRE_ERR_NONFINITE,
                "a float32 infinity in the input is refused");

    /* ---- the research version's rule, on large scores ------------------------- */
    /* Its bounds were float32 sums compared with a fixed slack of 1e-5. Here the
     * rows agree exactly outside the K1 columns read first, so the
     * Cauchy-Schwarz term is exactly zero and a bound is the score itself,
     * summed in another order. Scores are near 2e3, where float32 rounding is
     * about 1e-4, ten times the slack. */
    {
        double shared[D];
        for (int j = 0; j < D; ++j) shared[j] = 4.0 + unit();
        for (int v = 0; v < V; ++v)
            for (int j = 0; j < D; ++j) W[v * D + j] = to_bf16((float)(shared[j] + (j < K1 ? 0.01 * unit() : 0.0)));
    }
    if (apre_prepare(&T, W, V, D, mean, cn2, wn) != APRE_OK) return 1;
    int float_dropped = 0, ours_kept = 0;
    for (int q = 0; q < 40; ++q) {
        for (int j = 0; j < D; ++j) { x[j] = (float)((j < K1 ? 2.0 : 1.0) + 0.001 * unit()); X[j] = f32_bits(x[j]); }
        truth = exact_argmax(NULL, V);
        if (apre_screen(&T, x, K1, K2, xd, ord, p, rem, cand, &n, NULL) != APRE_OK) return 1;
        for (size_t t = 0; t < n; ++t) if (cand[t] == truth) { ours_kept++; break; }
        /* the float32 rule, on the same columns in the same order (ord, from the
         * screen above): stage 1 sums, the leading row's full float32 score, and
         * a row dropped when p1 + c + ||W_R - m_R|| ||x_R|| < best - 1e-5 */
        static float pf[V], rf[V];
        float pb = -1e30f; size_t b = 0;
        for (int v = 0; v < V; ++v) {
            float acc = 0.0f, r2 = 0.0f;
            for (int i = 0; i < K1; ++i) { size_t j = ord[i]; acc += (float)apre_bf16(W[v * D + j]) * x[j]; }
            for (int i = K1; i < D; ++i) { size_t j = ord[i]; float e = (float)apre_bf16(W[v * D + j]) - (float)mean[j]; r2 += e * e; }
            pf[v] = acc; rf[v] = r2;
            if (acc > pb) { pb = acc; b = (size_t)v; }
        }
        float best = 0.0f, cm = 0.0f, xr2 = 0.0f;
        for (int j = 0; j < D; ++j) best += (float)apre_bf16(W[b * D + j]) * x[j];
        for (int i = K1; i < D; ++i) { size_t j = ord[i]; cm += (float)mean[j] * x[j]; xr2 += x[j] * x[j]; }
        float a = rf[truth] * xr2, sq = 0.0f;
        if (a > 0.0f) { float r = a; for (int i = 0; i < 40; ++i) r = 0.5f * (r + a / r); sq = r; }
        if (pf[truth] + cm + sq < best - 1e-5f) float_dropped++;
    }
    printf("40 inputs with scores near 2e3: this header kept the exact winner %d times; the float32 rule with slack 1e-5 dropped it %d times\n",
           ours_kept, float_dropped);
    all &= line(ours_kept == 40, "with rigorous bounds the winner is never dropped");
    all &= line(float_dropped > 0, "with float32 bounds and a fixed slack it is: the slack is not a certificate");

    printf("%s\n", all ? "PASS  every line above holds." : "FAIL  a line above is BROKEN.");
    return all ? 0 : 1;
}
