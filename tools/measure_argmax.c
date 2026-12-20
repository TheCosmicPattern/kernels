/*
 * measure_argmax.c -- argmax_prescreen.h on a real model's output-vocabulary
 * projection, every answer settled exactly and checked against the exact
 * argmax over every row.
 *
 *   cc -std=c99 -O2 -Wall -Wextra -Werror -Iinclude -o measure_argmax tools/measure_argmax.c
 *   ./measure_argmax model.safetensors hidden.f32 [k1 k2] [--no-full]
 *
 * The matrix is the tensor named lm_head.weight, or model.embed_tokens.weight
 * when the model ties the two (SmolLM2 does). hidden.f32 holds float32 rows of
 * the model's width, as tools/hidden_states.py writes them. k1 and k2 default
 * to 44% and 67% of the width, as in the research version. For each row of
 * hidden.f32 it prints nothing; at the end it prints the survivors, the share
 * of products used, and how many answers equal the exact argmax over all rows
 * (--no-full skips that check). A sole survivor needs no further products.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "argmax_prescreen.h"
#include "tier_gemv.h"

#include "../src/tensor_file.h"

int main(int argc, char **argv) {
    int full_check = !(argc > 3 && strcmp(argv[argc - 1], "--no-full") == 0);
    int positional = argc - (full_check ? 0 : 1);
    size_t k1 = 0, k2 = 0;
    if ((positional != 3 && positional != 5) ||
        (positional == 5 && (!kernel_count_arg(argv[3], &k1) || !kernel_count_arg(argv[4], &k2)))) {
        fprintf(stderr, "usage: %s model.safetensors hidden.f32 [k1 k2] [--no-full]\n", argv[0]);
        return 2;
    }
    size_t V = 0, D = 0;
    uint16_t *W = kernel_load_matrix(argv[1], &V, &D);
    if (!W) { fprintf(stderr, "no bfloat16 lm_head.weight or model.embed_tokens.weight in %s\n", argv[1]); return 1; }
    if (positional == 3) {
        k1 = (D / 100) * 44 + ((D % 100) * 44 + 50) / 100;
        k2 = (D / 100) * 67 + ((D % 100) * 67 + 50) / 100;
    }
    if (!k1 || k1 >= k2 || k2 >= D) {
        fprintf(stderr, "screening requires 1 <= k1 < k2 < matrix width (%zu)\n", D);
        free(W);
        return 2;
    }

    size_t Q = 0;
    uint32_t *raw = kernel_load_inputs(argv[2],D,&Q);
    if (!raw) { free(W); fprintf(stderr,"expected complete, nonempty binary32 rows\n"); return 1; }
    float *X = malloc(Q*D*sizeof(*X));
    if (!X) { free(W); free(raw); return 1; }
    memcpy(X,raw,Q*D*sizeof(*X));
    free(raw);

    double *mean = malloc(D * 8), *cn2 = malloc(V * 8), *wn = malloc(V * 8), *xd = malloc(D * 8), *p = malloc(V * 8), *rem = malloc(V * 8);
    size_t *ord = malloc(D * sizeof(size_t));
    uint32_t *cand = malloc(V * 4);
    uint32_t *bits = malloc(D * sizeof(*bits));
    if (!bits || !mean || !cn2 || !wn || !xd || !p || !rem || !ord || !cand) return 1;
    apre_table_t T;
    if (apre_prepare(&T, W, V, D, mean, cn2, wn) != APRE_OK) { fprintf(stderr, "prepare failed\n"); return 1; }

    unsigned long long s1 = 0, s2s = 0, s2 = 0, s2max = 0, used = 0, full = 0;
    size_t agree = 0, checked = 0;
    for (size_t q = 0; q < Q; ++q) {
        const float *x = X + q * D;
        size_t n = 0; apre_stats_t st = {0};
        if (apre_screen(&T, x, k1, k2, xd, ord, p, rem, cand, &n, &st) != APRE_OK) { fprintf(stderr, "input %zu refused\n", q); return 1; }
        if (!n || st.stage3_survivors != n || st.stage2_survivors < n ||
            st.stage1_survivors < st.stage2_survivors ||
            st.macs_full != (uint64_t)V*D || !st.macs_screen) {
            fprintf(stderr,"input %zu has incomplete screening statistics\n",q);
            return 1;
        }
        memcpy(bits, x, D * sizeof(*bits));
        size_t pick;
        if (n == 1) pick = cand[0];
        else if (tier_gemv_best_row_bits(W, V, D, bits, cand, n, &pick) != TG_OK) return 1;
        s1 += st.stage1_survivors; s2s += st.stage2_survivors; s2 += n; if (n > s2max) s2max = n;
        used += st.macs_screen + (n == 1 ? 0 : (unsigned long long)n * D); full += st.macs_full;
        if (full_check) {
            size_t best;
            if (tier_gemv_best_row_bits(W, V, D, bits, NULL, V, &best) != TG_OK) return 1;
            checked++; agree += (best == pick);
        }
    }
    printf("matrix %zu x %zu, %zu inputs, k1 = %zu, k2 = %zu\n", V, D, Q, k1, k2);
    printf("rows kept: %.1f after stage 1, %.2f after stage 2, %.3f after stage 3 on average (at most %llu), sole survivors need no extra dot\n",
           (double)s1 / (double)Q, (double)s2s / (double)Q, (double)s2 / (double)Q, s2max);
    double percent = 100.0 * (double)used / (double)full;
    printf("products of a weight and an input, screen and exact settlement together: %.2f%% of the full product ", percent);
    if (used > full) printf("(%.2f%% extra)\n", percent - 100.0);
    else printf("(%.2f%% skipped)\n", 100.0 - percent);
    if (full_check) printf("answers equal to the exact argmax over all %zu rows: %zu of %zu\n", V, agree, checked);
    else puts("all-row verification skipped (--no-full)");
    free(W); free(X); free(mean); free(cn2); free(wn); free(xd);
    free(p); free(rem); free(ord); free(cand); free(bits);
    return (full_check && agree != checked) ? 1 : 0;
}
