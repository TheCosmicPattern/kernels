/*
 * exact_dot_example.c -- the smallest program that uses exact_dot_f40.h.
 *
 *   cc -std=c99 -O2 -Wall -Wextra -Werror -Iinclude -o exact_dot_example \
 *      examples/exact_dot_example.c && ./exact_dot_example
 *
 * It takes three terms whose float32 sum depends on the order they are added
 * in -- 1, -1 and 2^-41 -- and shows that the header returns the same exact
 * answer, 2^-41, for all six orders. It exits 0 only if every order agrees
 * with the exact value and at least one float32 order does not.
 *
 * The header itself uses no floating point and no libc. This example uses
 * both, only to print and to show what float32 does with the same terms.
 */
#include <stdio.h>
#include <string.h>

#include "exact_dot_f40.h"

/* The scratch area is about 1.6 MB. Keep it off the stack. */
static exact_dot_scratch_t scratch;

static uint32_t f32_bits(float v) { uint32_t b; memcpy(&b, &v, sizeof b); return b; }
static double f64_from_bits(uint64_t b) { double v; memcpy(&v, &b, sizeof v); return v; }

int main(void) {
    /* Weights are bfloat16 bit patterns: 1.0, -1.0, 1.0. */
    const uint16_t w[3] = { 0x3F80u, 0xBF80u, 0x3F80u };
    /* Inputs are float32 values: 1, 1, 2^-41. */
    const float x[3] = { 1.0f, 1.0f, 4.547473508864641e-13f };
    const float wf[3] = { 1.0f, -1.0f, 1.0f };
    static const int order[6][3] = {
        {0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}
    };
    const double want = 4.547473508864641e-13;   /* 2^-41, exactly representable */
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
    printf("%s\n", exact_ok && float_differs
           ? "PASS  the exact result is 2^-41 in every order; float32 is not."
           : "FAIL  see the rows above.");
    return (exact_ok && float_differs) ? 0 : 1;
}
