/*
 * exact_dot_example.c -- cancellation, rounding and the checked-call examples
 * in docs/exact_dot_f40.md.
 *
 *   cc -std=c99 -O2 -Wall -Wextra -Werror -Iinclude -o exact_dot_example \
 *      examples/exact_dot_example.c && ./exact_dot_example
 *
 * Part 1 takes three terms whose float32 sum depends on the order they are
 * added in -- 1, -1 and 2^-41 -- and shows that the header returns the same
 * exact answer, 2^-41, for all six orders.
 *
 * Part 2 runs the edges. Each line is something the page says, executed:
 * what the checked entry point refuses, and one row that this header rounded
 * the wrong way until its stage limit was raised.
 *
 * It exits 0 only if every line holds. The header itself uses no floating
 * point and no libc; this example uses both, to print and to show what
 * float32 does with the same terms.
 */
#include <stdio.h>
#include <string.h>

#include "exact_dot_f40.h"

/* The scratch area is about 1.6 MB. Keep it off the stack. */
static exact_dot_scratch_t scratch;
static uint16_t W[EXACT_DOT_MAX_K + 1];
static exact_f40_t X[EXACT_DOT_MAX_K + 1];

static uint32_t f32_bits(float v) { uint32_t b; memcpy(&b, &v, sizeof b); return b; }
static double f64_from_bits(uint64_t b) { double v; memcpy(&v, &b, sizeof v); return v; }

/* The value (-1)^neg * 2^e, written directly in the header's own format. */
static exact_f40_t pow2(int e, int neg) {
    exact_f40_t v;
    v.m = 1ULL << 39;
    v.xw = (uint64_t)((int)EXACT_F40_BIAS + e) | ((uint64_t)neg << 63);
    return v;
}

static int line(int ok, const char *what) {
    printf("  %s  %s\n", ok ? "ok    " : "BROKEN", what);
    return ok;
}

int main(void) {
    int all = 1;

    /* A local tail is a direction of rounding. Test whether it carries
       enough information for cancellation across independent tiles. */
    for (unsigned sign = 0; sign < 2; ++sign) {
        exact_xacc_t a = {0}, b = {0};
        exact_xacc_add(&a, 1, 0, sign, EXACT_F40_BIAS + 100);
        exact_xacc_add(&b, 1, 0, sign, EXACT_F40_BIAS + 100);
        exact_xacc_add(&a, 1, 0, sign, EXACT_F40_BIAS - 30);
        exact_xacc_add(&b, 1, 0, sign, EXACT_F40_BIAS - 31);
        if (!(a.valid && b.valid && a.lo == b.lo && a.hi == b.hi &&
              a.y == b.y && a.sgn == sign && b.sgn == sign &&
              a.tail == 1 && b.tail == 1)) return 1;
    }

    /* ---- Part 1: the same answer in every order ------------------------ */
    const uint16_t w[3] = { 0x3F80u, 0xBF80u, 0x3F80u };          /* bfloat16 1, -1, 1 */
    const float x[3] = { 1.0f, 1.0f, 4.547473508864641e-13f };    /* 1, 1, 2^-41 */
    const float wf[3] = { 1.0f, -1.0f, 1.0f };
    static const int order[6][3] = {
        {0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}
    };
    const double want = 4.547473508864641e-13;                    /* 2^-41 */
    int exact_ok = 1, float_differs = 0;

    printf("scratch area: %zu bytes; longest row: %u columns\n",
           sizeof scratch, (unsigned)EXACT_DOT_MAX_K);
    for (int p = 0; p < 6; ++p) {
        uint16_t wp[3];
        exact_f40_t xp[3];
        float naive = 0.0f;
        size_t stages = 0;
        for (int j = 0; j < 3; ++j) {
            wp[j] = w[order[p][j]];
            xp[j] = exact_f40_from_f32_bits(f32_bits(x[order[p][j]]));
            naive += wf[order[p][j]] * x[order[p][j]];
        }
        exact_f40_t r = exact_dot_bf16_f40(wp, xp, 3, &scratch, &stages);
        double got = f64_from_bits(exact_f40_to_f64_bits(r));
        printf("order %d%d%d   float32 sum % .6e   exact % .6e   stages %zu\n",
               order[p][0], order[p][1], order[p][2], (double)naive, got, stages);
        if (got != want) exact_ok = 0;
        if ((double)naive != want) float_differs = 1;
    }
    all &= line(exact_ok && float_differs,
                "three terms, six orders: exact is 2^-41 in all six; float32 is not");

    /* The large terms cancel across stages. Compare with the surviving term
       itself, including its sign, across the normal/subnormal BF16 boundary. */
    int survived = 0;
    for (int e = -133; e <= -121; ++e) {
        uint16_t magnitude = (uint16_t)(e < -126 ? 1u << (e + 133) : (unsigned)(e + 127) << 7);
        for (unsigned sign = 0; sign < 2; ++sign) {
            const uint16_t weight[] = {0x3f80u, (uint16_t)(magnitude | (sign << 15)), 0xd380u};
            const uint32_t input[] = {0x3f800000u, 0x3f800000u, 0x2b800000u};
            exact_f40_t expected = pow2(e, (int)sign);
            for (int i = 0; i < 6; ++i) {
                uint16_t wp[3];
                exact_f40_t xp[3], result = {0u, 0u};
                for (int j = 0; j < 3; ++j) {
                    wp[j] = weight[order[i][j]];
                    xp[j] = exact_f40_from_f32_bits(input[order[i][j]]);
                }
                exact_dot_status_t status = exact_dot_bf16_f40_checked(wp, xp, 3, &scratch, &result, NULL);
                survived += status == EXACT_DOT_OK && result.m == expected.m && result.xw == expected.xw;
            }
        }
    }
    all &= line(survived == 156, "156 signed cancellation cases retain their exact surviving term");

    /* ---- Part 1b: every evaluation tree and its rounding residual ------ */
    /* A sequential order fixes only which term comes first. Three terms can
     * also be added as a + (b + c): 6 orders x 2 bracketings = 12 ordered
     * evaluation trees. For each, the float32 result and its exact residual
     * are retained together. The residual is computed by this header as the
     * exact dot product of the three terms and minus the float result, so the
     * residual is carried exactly and not estimated. Rounded value plus
     * residual must equal the exact sum in every tree. */
    int trees = 0, float_zero = 0, float_exact = 0, cleave_ok = 1;
    for (int p = 0; p < 6; ++p) {
        for (int br = 0; br < 2; ++br) {
            float t[3];
            for (int j = 0; j < 3; ++j) t[j] = wf[order[p][j]] * x[order[p][j]];
            float img = br == 0 ? (t[0] + t[1]) + t[2] : t[0] + (t[1] + t[2]);
            const uint16_t wr[4] = { w[0], w[1], w[2], 0xBF80u };   /* the terms, and -1 */
            exact_f40_t xr[4];
            for (int j = 0; j < 3; ++j) xr[j] = exact_f40_from_f32_bits(f32_bits(x[j]));
            xr[3] = exact_f40_from_f32_bits(f32_bits(img));
            size_t st3 = 0;
            double un = f64_from_bits(exact_f40_to_f64_bits(exact_dot_bf16_f40(wr, xr, 4, &scratch, &st3)));
            if (br == 0)
                printf("tree (t%d + t%d) + t%d   ", order[p][0], order[p][1], order[p][2]);
            else
                printf("tree t%d + (t%d + t%d)   ", order[p][0], order[p][1], order[p][2]);
            printf("exact % .6e = rounded % .6e + residual % .6e\n", want, (double)img, un);
            if ((double)img + un != want) cleave_ok = 0;
            ++trees;
            if ((double)img == 0.0) ++float_zero;
            if ((double)img == want) ++float_exact;
        }
    }
    printf("12 evaluation trees: float32 gives 0 in %d and 2^-41 in %d\n", float_zero, float_exact);
    all &= line(trees == 12 && cleave_ok && float_zero == 8 && float_exact == 4,
                "three terms, 12 trees: rounded value + residual is exact; float32 drops 2^-41 in 8");

    /* ---- Part 2: the edges, executed ------------------------------------ */
    const exact_f40_t marker = pow2(7, 1);   /* distinguish refusal from a computed zero */
    exact_f40_t out = marker;
    size_t stages = 0;

    /* Zero products contribute neither exponent range nor carry bits. */
    W[0] = 0x3F80u; X[0] = pow2(0, 0);
    W[1] = 0x8000u; X[1] = pow2(100, 0);
    exact_f40_t one = X[0];
    all &= line(exact_dot_bf16_f40_checked(W, X, 2, &scratch, &out, &stages) == EXACT_DOT_OK
                && out.m == one.m && out.xw == one.xw && stages == 1,
                "a signed-zero weight times 2^100 leaves the unit row at one stage");
    W[1] = 0x3F80u; X[1] = pow2(-68, 0);
    W[2] = 0x7F7Fu; /* largest finite weight, paired with a zero input */
    size_t short_stages = 0;
    exact_f40_t short_row = exact_dot_bf16_f40(W, X, 2, &scratch, &short_stages);
    all &= line(exact_dot_bf16_f40_checked(W, X, EXACT_DOT_MAX_K, &scratch, &out, &stages) == EXACT_DOT_OK
                && short_stages == 2 && stages == short_stages && out.m == short_row.m
                && out.xw == short_row.xw && out.m == one.m && out.xw == one.xw,
                "1 + 2^-68 rounds to one in two stages at both 2 and 1536 columns");
    out = marker;

    /* A row one column longer than the limit, whose only non-zero term is the last. */
    memset(W, 0, sizeof W);
    for (size_t j = 0; j <= EXACT_DOT_MAX_K; ++j) X[j] = pow2(0, 0);
    W[EXACT_DOT_MAX_K] = 0x3F80u;
    exact_f40_t unchecked = exact_dot_bf16_f40(W, X, EXACT_DOT_MAX_K + 1u, &scratch, NULL);
    all &= line(unchecked.m == 0u,
                "1537-column row, unchecked call: the last column is dropped and the sum 1.0 comes back as 0");
    all &= line(exact_dot_bf16_f40_checked(W, X, EXACT_DOT_MAX_K + 1u, &scratch, &out, NULL)
                    == EXACT_DOT_ERR_ROW_TOO_LONG && out.m == marker.m && out.xw == marker.xw,
                "1537-column row, checked call: refused as too long, output untouched");

    /* A bfloat16 NaN among the weights. */
    W[0] = 0x7FC0u;
    all &= line(exact_dot_bf16_f40_checked(W, X, 1u, &scratch, &out, NULL) == EXACT_DOT_ERR_NONFINITE
                    && out.m == marker.m && out.xw == marker.xw,
                "bfloat16 NaN weight, checked call: refused as non-finite");
    W[0] = 0x7F80u;
    X[0].m = 0u;
    all &= line(exact_dot_bf16_f40_checked(W, X, 1u, &scratch, &out, NULL) == EXACT_DOT_ERR_NONFINITE
                    && out.m == marker.m && out.xw == marker.xw,
                "bfloat16 infinity weight with a zero input: refused as non-finite");

    /* The same storage still contains infinity at W[0]. No column
       participates in the empty row, so its exact sum is zero. */
    all &= line(exact_dot_bf16_f40_checked(W, X, 0u, &scratch, &out, NULL) == EXACT_DOT_OK
                    && out.m == 0u && out.xw == 0u,
                "zero columns with valid arrays: success, output replaced with zero");

    /* float32 inputs are screened by the caller, with the helper. */
    all &= line(!exact_f32_bits_is_finite(0x7F800000u) && !exact_f32_bits_is_finite(0x7FC00000u)
                    && exact_f32_bits_is_finite(f32_bits(1.0f)) && exact_f32_bits_is_finite(0x00000001u),
                "float32 infinity and NaN bits are reported non-finite; 1.0 and the smallest subnormal are finite");

    /* Six pairs cancel exactly. The final +2^-400 moves the sum above the
     * midpoint 1 + 2^-40. The old eight-stage loop missed that term.
     * The current wide path rounds up to 1 + 2^-39 without splitting
     * the inputs into stages. */
    size_t k = 0;
    X[k] = pow2(0, 0);   W[k++] = 0x3F80u;
    X[k] = pow2(-40, 0); W[k++] = 0x3F80u;
    for (int c = 0; c < 6; ++c) {
        X[k] = pow2(-100 - 41 * c, 0); W[k++] = 0x3F80u;
        X[k] = pow2(-100 - 41 * c, 0); W[k++] = 0xBF80u;
    }
    X[k] = pow2(-400, 0); W[k++] = 0x3F80u;
    exact_dot_status_t st = exact_dot_bf16_f40_checked(W, X, k, &scratch, &out, &stages);
    printf("nine exponent clusters: status %d, significand 0x%llx, stages %zu\n",
           (int)st, (unsigned long long)out.m, stages);
    all &= line(st == EXACT_DOT_OK && out.m == (1ULL << 39) + 1u
                    && (out.xw & 0xFFFFu) == EXACT_F40_BIAS && stages == 0u,
                "nine exponent clusters: the last term breaks the tie in the wide sum");

    printf("%s\n", all ? "PASS  every line above holds."
                       : "FAIL  a line above is BROKEN.");
    return all ? 0 : 1;
}
